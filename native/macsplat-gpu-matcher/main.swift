// Mac-Splat GPU SIFT matcher.
//
// A Metal replacement for the descriptor matching inside `colmap sequential_matcher` on macOS, where COLMAP has no
// GPU path. Geometric verification stays in COLMAP (`colmap geometric_verifier`). The pipeline calls it from
// src-tauri/src/engines/gpu_matcher.rs; any failure there falls back to the CPU matcher.
//
// Subcommands:
//   self-test <metallib>
//       Exact GPU-vs-CPU comparison on synthetic descriptors. Exit 0 only if every row matches.
//   queries <database.db> <period> <out.txt>
//       Writes the names of every <period>-th image in name order (COLMAP's loop-detection queries).
//   match <database.db> <metallib> <overlap> [<retrieval.log> <num_images>]
//       Builds COLMAP's sequential pairs (quadratic overlap: offsets 2^0..2^(overlap-1) in name order) plus, if given,
//       the loop-detection pairs parsed from a `colmap vocab_tree_retriever` log (first <num_images> results per
//       query, self excluded). Matches them on the GPU with COLMAP's brute-force semantics (angle = acos(dot/512^2),
//       ratio test 0.8 on angles, max distance 0.7, cross-check) and writes the `matches` table.
//       Refuses to run if `matches` or `two_view_geometries` already has rows.
//
// Descriptors are stored as half (uint8/512 is exact in half) and accumulated in fp32, so every dot product is exact.

import Foundation
import Metal
import SQLite3

let kPairBase: Int64 = 2147483647
let SQLITE_TRANSIENT = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
let kernelName = "top2_rows_v3_rb2"
let rowsPerThreadgroup = 64  // 4 simdgroups x 2 row blocks x 8 rows
let maxRatio: Float = 0.8
let maxDistance: Float = 0.7

func die(_ msg: String) -> Never {
    FileHandle.standardError.write(("macsplat-gpu-matcher: " + msg + "\n").data(using: .utf8)!)
    exit(1)
}

func log(_ msg: String) {
    print(msg)
    fflush(stdout)
}

func padded(_ n: Int) -> Int { (n + rowsPerThreadgroup - 1) / rowsPerThreadgroup * rowsPerThreadgroup }

// MARK: - GPU

final class Matcher {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let pso: MTLComputePipelineState

    init(metallib: String) {
        guard let device = MTLCreateSystemDefaultDevice() else { die("no Metal device") }
        self.device = device
        guard let queue = device.makeCommandQueue() else { die("cannot create command queue") }
        self.queue = queue
        do {
            let lib = try device.makeLibrary(URL: URL(fileURLWithPath: metallib))
            guard let fn = lib.makeFunction(name: kernelName) else { die("kernel \(kernelName) missing") }
            pso = try device.makeComputePipelineState(function: fn)
        } catch {
            die("cannot load \(metallib): \(error)")
        }
    }

    struct Desc { let rows: Int; let buf: MTLBuffer }

    func upload(_ raw: UnsafeBufferPointer<UInt8>, rows: Int) -> Desc {
        let n = padded(max(rows, 1))
        guard let buf = device.makeBuffer(length: n * 128 * 2, options: .storageModeShared) else {
            die("out of GPU memory")
        }
        let h = buf.contents().bindMemory(to: Float16.self, capacity: n * 128)
        for i in 0..<(rows * 128) { h[i] = Float16(Float(raw[i]) / 512) }
        for i in (rows * 128)..<(n * 128) { h[i] = 0 }
        return Desc(rows: rows, buf: buf)
    }

    struct Out { let best: MTLBuffer; let second: MTLBuffer; let idx: MTLBuffer }

    func makeOut(_ n: Int) -> Out {
        func b() -> MTLBuffer {
            guard let x = device.makeBuffer(length: max(n, 1) * 4, options: .storageModeShared) else {
                die("out of GPU memory")
            }
            return x
        }
        return Out(best: b(), second: b(), idx: b())
    }

    func encode(_ enc: MTLComputeCommandEncoder, _ a: Desc, _ b: Desc, _ out: Out) {
        struct Params { var na: UInt32; var nb: UInt32 }
        var p = Params(na: UInt32(a.rows), nb: UInt32(b.rows))
        enc.setComputePipelineState(pso)
        enc.setBuffer(a.buf, offset: 0, index: 0)
        enc.setBuffer(b.buf, offset: 0, index: 1)
        enc.setBytes(&p, length: MemoryLayout<Params>.size, index: 2)
        enc.setBuffer(out.best, offset: 0, index: 3)
        enc.setBuffer(out.second, offset: 0, index: 4)
        enc.setBuffer(out.idx, offset: 0, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: padded(max(a.rows, 1)) / rowsPerThreadgroup, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
}

/// COLMAP one-way test on angles. Kernel values are dot/512^2.
func oneWay(_ o: Matcher.Out, _ n: Int) -> [Int32] {
    let best = o.best.contents().bindMemory(to: Float.self, capacity: n)
    let second = o.second.contents().bindMemory(to: Float.self, capacity: n)
    let idx = o.idx.contents().bindMemory(to: Int32.self, capacity: n)
    var m = [Int32](repeating: -1, count: n)
    for i in 0..<n {
        if idx[i] < 0 { continue }
        let bd = acos(min(best[i], 1)), sd = acos(min(second[i], 1))
        if bd > maxDistance || bd >= maxRatio * sd { continue }
        m[i] = idx[i]
    }
    return m
}

func crossChecked(_ m12: [Int32], _ m21: [Int32]) -> [UInt32] {
    var flat: [UInt32] = []
    for (i, j) in m12.enumerated() where j >= 0 && m21[Int(j)] == Int32(i) {
        flat.append(UInt32(i))
        flat.append(UInt32(j))
    }
    return flat
}

// MARK: - self-test

func selfTest(_ metallib: String) {
    let m = Matcher(metallib: metallib)
    var rng = SystemRandomNumberGenerator()
    var failures = 0
    // Sizes that are not multiples of the tile sizes, including a single row.
    for (na, nb) in [(1, 9), (77, 130), (300, 701), (1025, 513)] {
        var a = [UInt8](repeating: 0, count: na * 128)
        var b = [UInt8](repeating: 0, count: nb * 128)
        for i in a.indices { a[i] = UInt8.random(in: 0...255, using: &rng) }
        for i in b.indices { b[i] = UInt8.random(in: 0...255, using: &rng) }
        // Plant exact duplicates so ties and near matches are exercised.
        for r in stride(from: 0, to: min(na, nb), by: 7) {
            for k in 0..<128 { b[r * 128 + k] = a[r * 128 + k] }
        }
        let da = a.withUnsafeBufferPointer { m.upload($0, rows: na) }
        let db = b.withUnsafeBufferPointer { m.upload($0, rows: nb) }
        let out = m.makeOut(na)
        let cmd = m.queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        m.encode(enc, da, db, out)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let e = cmd.error { die("GPU error: \(e)") }
        let best = out.best.contents().bindMemory(to: Float.self, capacity: na)
        let second = out.second.contents().bindMemory(to: Float.self, capacity: na)
        let idx = out.idx.contents().bindMemory(to: Int32.self, capacity: na)
        for i in 0..<na {
            var rb: Int32 = -1, rs: Int32 = -1, ri: Int32 = -1
            for j in 0..<nb {
                var d: Int32 = 0
                for k in 0..<128 { d += Int32(a[i * 128 + k]) * Int32(b[j * 128 + k]) }
                if d > rb { rs = rb; rb = d; ri = Int32(j) } else if d > rs { rs = d }
            }
            let gb = Int32((best[i] * 262144).rounded()), gs = Int32((second[i] * 262144).rounded())
            if gb != rb || idx[i] != ri || (nb > 1 && gs != rs) { failures += 1 }
        }
    }
    if failures > 0 { die("self-test failed: \(failures) rows differ from the exact CPU result") }
    log("self-test passed (\(m.device.name))")
}

// MARK: - database

final class Database {
    var db: OpaquePointer?
    init(_ path: String) {
        guard sqlite3_open(path, &db) == SQLITE_OK else { die("cannot open \(path)") }
    }
    deinit { sqlite3_close(db) }

    func exec(_ sql: String) {
        var err: UnsafeMutablePointer<CChar>?
        if sqlite3_exec(db, sql, nil, nil, &err) != SQLITE_OK { die("sqlite: \(String(cString: err!))") }
    }

    func scalar(_ sql: String) -> Int64 {
        var st: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &st, nil) == SQLITE_OK else { die("sqlite prepare failed: \(sql)") }
        defer { sqlite3_finalize(st) }
        return sqlite3_step(st) == SQLITE_ROW ? sqlite3_column_int64(st, 0) : 0
    }

    /// (image_id, name) in name order, as COLMAP's sequential pairing orders images.
    func imagesByName() -> [(Int64, String)] {
        var st: OpaquePointer?
        sqlite3_prepare_v2(db, "SELECT image_id, name FROM images", -1, &st, nil)
        defer { sqlite3_finalize(st) }
        var r: [(Int64, String)] = []
        while sqlite3_step(st) == SQLITE_ROW {
            r.append((sqlite3_column_int64(st, 0), String(cString: sqlite3_column_text(st, 1))))
        }
        // COLMAP sorts with std::string operator< (bytewise).
        return r.sorted { Array($0.1.utf8).lexicographicallyPrecedes(Array($1.1.utf8)) }
    }
}

// MARK: - pairs

func sequentialPairs(_ ids: [Int64], overlap: Int) -> [(Int64, Int64)] {
    var out: [(Int64, Int64)] = []
    for i in ids.indices {
        for k in 0..<overlap {
            let j = i + (1 << k)
            if j < ids.count { out.append((ids[i], ids[j])) }
        }
    }
    return out
}

/// Parse `colmap vocab_tree_retriever` log lines: "Querying for image NAME [" followed by "image_id=ID," lines.
func loopPairs(log path: String, numImages: Int, nameToId: [String: Int64]) -> [(Int64, Int64)] {
    guard let text = try? String(contentsOfFile: path, encoding: .utf8) else { die("cannot read \(path)") }
    var out: [(Int64, Int64)] = []
    var query: Int64?
    var taken = 0
    var queries = 0
    for line in text.split(separator: "\n") {
        if let r = line.range(of: "Querying for image ") {
            let rest = line[r.upperBound...]
            guard let end = rest.range(of: " [") else { die("unexpected retriever line: \(line)") }
            let name = String(rest[..<end.lowerBound])
            guard let id = nameToId[name] else { die("retriever returned unknown image \(name)") }
            query = id
            taken = 0
            queries += 1
        } else if let q = query, let r = line.range(of: "image_id=") {
            let rest = line[r.upperBound...]
            guard let comma = rest.firstIndex(of: ","), let id = Int64(rest[..<comma]) else {
                die("unexpected retriever line: \(line)")
            }
            taken += 1
            if taken <= numImages && id != q { out.append((q, id)) }
        }
    }
    if queries == 0 { die("no queries found in \(path)") }
    return out
}

// MARK: - match

func runMatch(dbPath: String, metallib: String, overlap: Int, retrievalLog: String?, numImages: Int) {
    let t0 = Date()
    let db = Database(dbPath)
    if db.scalar("SELECT count(*) FROM matches") > 0 || db.scalar("SELECT count(*) FROM two_view_geometries") > 0 {
        die("database already has matches; refusing to overwrite")
    }
    let images = db.imagesByName()
    let ids = images.map { $0.0 }
    var nameToId: [String: Int64] = [:]
    for (id, name) in images { nameToId[name] = id }

    log("Generating sequential image pairs")
    var seen = Set<Int64>()
    var pairs: [(Int64, Int64)] = []
    func add(_ a: Int64, _ b: Int64) {
        if a == b { return }
        let (i, j) = a < b ? (a, b) : (b, a)
        if seen.insert(i * kPairBase + j).inserted { pairs.append((i, j)) }
    }
    for (a, b) in sequentialPairs(ids, overlap: overlap) { add(a, b) }
    if let path = retrievalLog {
        log("Loop detection pairs from vocabulary tree retrieval")
        for (a, b) in loopPairs(log: path, numImages: numImages, nameToId: nameToId) { add(a, b) }
    }
    log("pairs: \(pairs.count)")

    let m = Matcher(metallib: metallib)
    var descs: [Int64: Matcher.Desc] = [:]
    do {
        var st: OpaquePointer?
        sqlite3_prepare_v2(db.db, "SELECT image_id, rows, cols, data FROM descriptors", -1, &st, nil)
        while sqlite3_step(st) == SQLITE_ROW {
            let id = sqlite3_column_int64(st, 0)
            let rows = Int(sqlite3_column_int(st, 1))
            let cols = Int(sqlite3_column_int(st, 2))
            if rows == 0 { descs[id] = m.upload(UnsafeBufferPointer(start: nil, count: 0), rows: 0); continue }
            guard cols == 128 else { die("descriptor cols \(cols) != 128") }
            guard Int(sqlite3_column_bytes(st, 3)) == rows * cols else { die("descriptor blob is not uint8") }
            let ptr = sqlite3_column_blob(st, 3)!.assumingMemoryBound(to: UInt8.self)
            descs[id] = m.upload(UnsafeBufferPointer(start: ptr, count: rows * cols), rows: rows)
        }
        sqlite3_finalize(st)
    }
    log(String(format: "loaded %d descriptor sets in %.1f s", descs.count, Date().timeIntervalSince(t0)))

    let maxRows = descs.values.map { padded(max($0.rows, 1)) }.max() ?? rowsPerThreadgroup
    let inflight = 3
    let outs = (0..<inflight).map { _ in (m.makeOut(maxRows), m.makeOut(maxRows)) }
    var cmds: [MTLCommandBuffer?] = Array(repeating: nil, count: inflight)
    var results: [(Int64, [UInt32])] = []
    results.reserveCapacity(pairs.count)
    let tm = Date()
    let reportEvery = max(1, pairs.count / 200)

    func finish(_ k: Int) {
        let slot = k % inflight
        if let cmd = cmds[slot] {
            cmd.waitUntilCompleted()
            if let e = cmd.error { die("GPU error: \(e)") }
        }
        let (i1, i2) = pairs[k]
        let a = descs[i1]!, b = descs[i2]!
        var flat: [UInt32] = []
        if a.rows > 0 && b.rows > 0 {
            flat = crossChecked(oneWay(outs[slot].0, a.rows), oneWay(outs[slot].1, b.rows))
        }
        results.append((i1 * kPairBase + i2, flat))
        if (k + 1) % reportEvery == 0 || k + 1 == pairs.count {
            log("Matching block [\(k + 1)/\(pairs.count)]")
        }
    }

    for k in 0..<pairs.count {
        let slot = k % inflight
        if k >= inflight { finish(k - inflight) }
        let (i1, i2) = pairs[k]
        guard let a = descs[i1], let b = descs[i2] else { die("missing descriptors for pair \(i1) \(i2)") }
        if a.rows == 0 || b.rows == 0 { cmds[slot] = nil; continue }
        guard let cmd = m.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            die("cannot create command buffer")
        }
        m.encode(enc, a, b, outs[slot].0)
        m.encode(enc, b, a, outs[slot].1)
        enc.endEncoding()
        cmd.commit()
        cmds[slot] = cmd
    }
    for k in max(0, pairs.count - inflight)..<pairs.count { finish(k) }
    let total = results.reduce(0) { $0 + $1.1.count / 2 }
    log(String(format: "matched %d pairs in %.1f s, %d matches", pairs.count, Date().timeIntervalSince(tm), total))

    db.exec("BEGIN")
    var ins: OpaquePointer?
    sqlite3_prepare_v2(db.db, "INSERT INTO matches (pair_id, rows, cols, data) VALUES (?, ?, 2, ?)", -1, &ins, nil)
    for (pid, flat) in results {
        sqlite3_bind_int64(ins, 1, pid)
        sqlite3_bind_int(ins, 2, Int32(flat.count / 2))
        if flat.isEmpty {
            sqlite3_bind_zeroblob(ins, 3, 0)
        } else {
            flat.withUnsafeBytes { _ = sqlite3_bind_blob(ins, 3, $0.baseAddress, Int32($0.count), SQLITE_TRANSIENT) }
        }
        if sqlite3_step(ins) != SQLITE_DONE { die("insert failed") }
        sqlite3_reset(ins)
    }
    sqlite3_finalize(ins)
    db.exec("COMMIT")
    log(String(format: "wrote matches; total %.1f s", Date().timeIntervalSince(t0)))
}

// MARK: - main

let argv = Array(CommandLine.arguments.dropFirst())
switch argv.first {
case "self-test" where argv.count == 2:
    selfTest(argv[1])
case "queries" where argv.count == 4:
    guard let period = Int(argv[2]), period > 0 else { die("bad period") }
    let images = Database(argv[1]).imagesByName()
    let names = stride(from: 0, to: images.count, by: period).map { images[$0].1 }
    do {
        try (names.joined(separator: "\n") + "\n").write(toFile: argv[3], atomically: true, encoding: .utf8)
    } catch {
        die("cannot write \(argv[3]): \(error)")
    }
    log("queries: \(names.count)")
case "match" where argv.count == 4 || argv.count == 6:
    guard let overlap = Int(argv[3]), overlap > 0, overlap < 31 else { die("bad overlap") }
    let numImages = argv.count == 6 ? Int(argv[5]) ?? -1 : 0
    if argv.count == 6 && numImages <= 0 { die("bad num_images") }
    runMatch(dbPath: argv[1], metallib: argv[2], overlap: overlap,
             retrievalLog: argv.count == 6 ? argv[4] : nil, numImages: numImages)
default:
    die("usage: macsplat-gpu-matcher self-test <metallib> | queries <db> <period> <out> | match <db> <metallib> <overlap> [<retrieval.log> <num_images>]")
}
