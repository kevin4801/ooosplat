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
//   match <database.db> <metallib> <overlap> [<retrieval.log> <num_images> [--wait <period>]]
//       Builds COLMAP's sequential pairs (quadratic overlap: offsets 2^0..2^(overlap-1) in name order) plus, if given,
//       the loop-detection pairs parsed from a `colmap vocab_tree_retriever` log (first <num_images> results per
//       query, self excluded). Matches them on the GPU with COLMAP's brute-force semantics (angle = acos(dot/512^2),
//       ratio test 0.8 on angles, max distance 0.7, cross-check) and writes the `matches` table.
//       With --wait, the retrieval runs at the same time: the sequential pairs are matched first, then the tool
//       waits for <retrieval.log>.done (or exits on <retrieval.log>.failed) before adding the loop pairs. <period> is
//       the loop-detection period, used only to estimate the progress total until the log is read.
//       Refuses to run if `matches` or `two_view_geometries` already has rows.
//
// One kernel pass gives both directions (A rows against B, and B rows against A via per-group column partials).
// Descriptors are stored as half (uint8/512 is exact in half) and accumulated in fp32, so every dot product is exact.

import Foundation
import Metal
import SQLite3

let kPairBase: Int64 = 2147483647
let SQLITE_TRANSIENT = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
let kernelName = "top2_rows_cols_v4_rb2"
let reduceName = "reduce_cols"
let rowsPerThreadgroup = 64  // 4 simdgroups x 2 row blocks x 8 rows
let rowsPerGroup = 16        // A rows per simdgroup; one column partial per group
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
    let reducePso: MTLComputePipelineState

    init(metallib: String) {
        guard let device = MTLCreateSystemDefaultDevice() else { die("no Metal device") }
        self.device = device
        guard let queue = device.makeCommandQueue() else { die("cannot create command queue") }
        self.queue = queue
        do {
            let lib = try device.makeLibrary(URL: URL(fileURLWithPath: metallib))
            guard let fn = lib.makeFunction(name: kernelName) else { die("kernel \(kernelName) missing") }
            guard let rf = lib.makeFunction(name: reduceName) else { die("kernel \(reduceName) missing") }
            pso = try device.makeComputePipelineState(function: fn)
            reducePso = try device.makeComputePipelineState(function: rf)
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

    /// Column partials for A with up to `maxRowsA` rows against B with up to `maxRowsB` rows.
    func makePartials(maxRowsA: Int, maxRowsB: Int) -> MTLBuffer {
        let groups = padded(max(maxRowsA, 1)) / rowsPerGroup
        guard let x = device.makeBuffer(length: groups * max(maxRowsB, 1) * 12, options: .storageModePrivate) else {
            die("out of GPU memory")
        }
        return x
    }

    /// One pass over A x B^T: each A row's top-2 over B into `outA`, and each B row's top-2 over A into `outB`.
    func encode(_ enc: MTLComputeCommandEncoder, _ a: Desc, _ b: Desc, _ outA: Out, _ outB: Out, _ part: MTLBuffer) {
        struct Params { var na: UInt32; var nb: UInt32 }
        struct ColParams { var nb: UInt32; var groups: UInt32 }
        var p = Params(na: UInt32(a.rows), nb: UInt32(b.rows))
        let tgs = padded(max(a.rows, 1)) / rowsPerThreadgroup
        enc.setComputePipelineState(pso)
        enc.setBuffer(a.buf, offset: 0, index: 0)
        enc.setBuffer(b.buf, offset: 0, index: 1)
        enc.setBytes(&p, length: MemoryLayout<Params>.size, index: 2)
        enc.setBuffer(outA.best, offset: 0, index: 3)
        enc.setBuffer(outA.second, offset: 0, index: 4)
        enc.setBuffer(outA.idx, offset: 0, index: 5)
        enc.setBuffer(part, offset: 0, index: 6)
        enc.dispatchThreadgroups(MTLSize(width: tgs, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.memoryBarrier(scope: .buffers)
        var c = ColParams(nb: UInt32(b.rows), groups: UInt32(tgs * rowsPerThreadgroup / rowsPerGroup))
        enc.setComputePipelineState(reducePso)
        enc.setBuffer(part, offset: 0, index: 0)
        enc.setBytes(&c, length: MemoryLayout<ColParams>.size, index: 1)
        enc.setBuffer(outB.best, offset: 0, index: 2)
        enc.setBuffer(outB.second, offset: 0, index: 3)
        enc.setBuffer(outB.idx, offset: 0, index: 4)
        enc.dispatchThreads(MTLSize(width: b.rows, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(256, reducePso.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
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
        let outA = m.makeOut(na), outB = m.makeOut(nb)
        let part = m.makePartials(maxRowsA: na, maxRowsB: nb)
        let cmd = m.queue.makeCommandBuffer()!
        let enc = cmd.makeComputeCommandEncoder()!
        m.encode(enc, da, db, outA, outB, part)
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let e = cmd.error { die("GPU error: \(e)") }
        var dots = [Int32](repeating: 0, count: na * nb)
        for i in 0..<na {
            for j in 0..<nb {
                var d: Int32 = 0
                for k in 0..<128 { d += Int32(a[i * 128 + k]) * Int32(b[j * 128 + k]) }
                dots[i * nb + j] = d
            }
        }
        // Exact top-2 with the smallest index on ties, in both directions.
        func check(_ out: Matcher.Out, rows: Int, cols: Int, dot: (Int, Int) -> Int32) {
            let best = out.best.contents().bindMemory(to: Float.self, capacity: rows)
            let second = out.second.contents().bindMemory(to: Float.self, capacity: rows)
            let idx = out.idx.contents().bindMemory(to: Int32.self, capacity: rows)
            for i in 0..<rows {
                var rb: Int32 = -1, rs: Int32 = -1, ri: Int32 = -1
                for j in 0..<cols {
                    let d = dot(i, j)
                    if d > rb { rs = rb; rb = d; ri = Int32(j) } else if d > rs { rs = d }
                }
                let gb = Int32((best[i] * 262144).rounded()), gs = Int32((second[i] * 262144).rounded())
                if gb != rb || idx[i] != ri || (cols > 1 && gs != rs) { failures += 1 }
            }
        }
        check(outA, rows: na, cols: nb) { dots[$0 * nb + $1] }
        check(outB, rows: nb, cols: na) { dots[$1 * nb + $0] }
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

/// Block until `<path>.done` exists; exit on `<path>.failed`, on a 4 h timeout, or if the parent process is gone.
func waitForMarker(_ path: String, what: String) {
    let fm = FileManager.default
    let deadline = Date().addingTimeInterval(4 * 3600)
    while true {
        if fm.fileExists(atPath: path + ".done") { return }
        if fm.fileExists(atPath: path + ".failed") { die("\(what) failed") }
        if getppid() == 1 { die("parent exited while waiting for \(what)") }
        if Date() > deadline { die("timed out waiting for \(what)") }
        usleep(50_000)
    }
}

func runMatch(dbPath: String, metallib: String, overlap: Int, retrievalLog: String?, numImages: Int, waitPeriod: Int?) {
    let t0 = Date()
    let db = Database(dbPath)
    if db.scalar("SELECT count(*) FROM matches") > 0 || db.scalar("SELECT count(*) FROM two_view_geometries") > 0 {
        die("database already has matches; refusing to overwrite")
    }
    let m = Matcher(metallib: metallib)

    // Image order: COLMAP sorts image names bytewise.
    let order: [String] = db.imagesByName().map { $0.1 }
    var position: [String: Int] = [:]
    for (i, name) in order.enumerated() { position[name] = i }
    var nameToId: [String: Int64] = [:]
    var idAt = [Int64](repeating: -1, count: order.count)
    var descs: [Int64: Matcher.Desc] = [:]
    var loadedPrefix = 0

    /// Load every image and its descriptors.
    func loadNewImages(expectPrefix: Int) {
        for (id, name) in db.imagesByName() where nameToId[name] == nil {
            guard let pos = position[name] else { die("database image \(name) is not in the expected image list") }
            nameToId[name] = id
            idAt[pos] = id
        }
        guard nameToId.count == expectPrefix, idAt[0..<expectPrefix].allSatisfy({ $0 >= 0 }) else {
            die("database images do not match the expected first \(expectPrefix) names")
        }
        var st: OpaquePointer?
        sqlite3_prepare_v2(db.db, "SELECT image_id, rows, cols, data FROM descriptors", -1, &st, nil)
        while sqlite3_step(st) == SQLITE_ROW {
            let id = sqlite3_column_int64(st, 0)
            if descs[id] != nil { continue }
            let rows = Int(sqlite3_column_int(st, 1))
            let cols = Int(sqlite3_column_int(st, 2))
            if rows == 0 { descs[id] = m.upload(UnsafeBufferPointer(start: nil, count: 0), rows: 0); continue }
            guard cols == 128 else { die("descriptor cols \(cols) != 128") }
            guard Int(sqlite3_column_bytes(st, 3)) == rows * cols else { die("descriptor blob is not uint8") }
            let ptr = sqlite3_column_blob(st, 3)!.assumingMemoryBound(to: UInt8.self)
            descs[id] = m.upload(UnsafeBufferPointer(start: ptr, count: rows * cols), rows: rows)
        }
        sqlite3_finalize(st)
        loadedPrefix = expectPrefix
    }

    // Sequential pairs by position (quadratic overlap), ordered by the later image.
    log("Generating sequential image pairs")
    var seqByPos: [(Int, Int)] = []
    for i in order.indices {
        for k in 0..<overlap where i + (1 << k) < order.count { seqByPos.append((i, i + (1 << k))) }
    }
    seqByPos.sort { $0.1 != $1.1 ? $0.1 < $1.1 : $0.0 < $1.0 }
    var seqNext = 0

    var seen = Set<Int64>()
    var pairs: [(Int64, Int64)] = []
    func add(_ a: Int64, _ b: Int64) {
        if a == b { return }
        let (i, j) = a < b ? (a, b) : (b, a)
        if seen.insert(i * kPairBase + j).inserted { pairs.append((i, j)) }
    }
    func addReadySequentialPairs() {
        while seqNext < seqByPos.count && seqByPos[seqNext].1 < loadedPrefix {
            add(idAt[seqByPos[seqNext].0], idAt[seqByPos[seqNext].1])
            seqNext += 1
        }
    }
    func addLoopPairs(_ path: String) {
        log("Loop detection pairs from vocabulary tree retrieval")
        for (a, b) in loopPairs(log: path, numImages: numImages, nameToId: nameToId) { add(a, b) }
        log("pairs: \(pairs.count)")
    }

    loadNewImages(expectPrefix: order.count)
    log(String(format: "loaded %d descriptor sets in %.1f s", descs.count, Date().timeIntervalSince(t0)))
    addReadySequentialPairs()
    var pendingLog: String? = nil
    if let path = retrievalLog {
        if waitPeriod == nil { addLoopPairs(path) } else { pendingLog = path }
    }
    if retrievalLog == nil { log("pairs: \(pairs.count)") }
    // Progress total until the loop pairs are known: at most (num_images - 1) new pairs per query.
    var progressTotal = seqByPos.count
    if pendingLog != nil, let period = waitPeriod {
        progressTotal += (order.count + period - 1) / period * max(numImages - 1, 0)
    } else if pendingLog == nil {
        progressTotal = max(progressTotal, pairs.count)
    }
    var reportEvery = max(1, progressTotal / 200)
    func moreInputPending() -> Bool { pendingLog != nil }

    var maxRows = max(rowsPerThreadgroup, descs.values.map { padded(max($0.rows, 1)) }.max() ?? rowsPerThreadgroup)
    let inflight = 3
    var outs = (0..<inflight).map { _ in
        (m.makeOut(maxRows), m.makeOut(maxRows), m.makePartials(maxRowsA: maxRows, maxRowsB: maxRows))
    }
    var cmds: [MTLCommandBuffer?] = Array(repeating: nil, count: inflight)
    var results: [(Int64, [UInt32])] = []
    let tm = Date()

    var finished = 0
    /// Collect pair k's result. Pairs are finished in order and at most once.
    func finish(_ k: Int) {
        if k < finished { return }
        precondition(k == finished, "pairs must finish in order")
        finished = k + 1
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
        if (k + 1) % reportEvery == 0 || (!moreInputPending() && k + 1 == pairs.count) {
            log("Matching block [\(k + 1)/\(moreInputPending() ? max(progressTotal, k + 1) : pairs.count)]")
        }
    }

    var k = 0
    while true {
        if k == pairs.count {
            if let path = pendingLog {
                waitForMarker(path, what: "vocabulary tree retrieval")
                pendingLog = nil
                addLoopPairs(path)
                reportEvery = max(1, pairs.count / 200)
                continue
            }
            break
        }
        defer { k += 1 }
        let slot = k % inflight
        if k >= inflight { finish(k - inflight) }
        let (i1, i2) = pairs[k]
        guard let a = descs[i1], let b = descs[i2] else { die("missing descriptors for pair \(i1) \(i2)") }
        if a.rows == 0 || b.rows == 0 { cmds[slot] = nil; continue }
        let need = padded(max(a.rows, b.rows))
        if need > maxRows {
            // More features than the buffers hold: finish the in-flight pairs, then grow the buffers.
            for j in max(0, k - inflight)..<k { finish(j) }
            maxRows = need
            outs = (0..<inflight).map { _ in
                (m.makeOut(maxRows), m.makeOut(maxRows), m.makePartials(maxRowsA: maxRows, maxRowsB: maxRows))
            }
        }
        guard let cmd = m.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
            die("cannot create command buffer")
        }
        m.encode(enc, a, b, outs[slot].0, outs[slot].1, outs[slot].2)
        enc.endEncoding()
        cmd.commit()
        cmds[slot] = cmd
    }
    for j in max(0, pairs.count - inflight)..<pairs.count { finish(j) }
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
case "match" where argv.count == 4 || argv.count == 6 || (argv.count == 8 && argv[6] == "--wait"):
    guard let overlap = Int(argv[3]), overlap > 0, overlap < 31 else { die("bad overlap") }
    let numImages = argv.count >= 6 ? Int(argv[5]) ?? -1 : 0
    if argv.count >= 6 && numImages <= 0 { die("bad num_images") }
    var waitPeriod: Int? = nil
    if argv.count == 8 {
        guard let period = Int(argv[7]), period > 0 else { die("bad period") }
        waitPeriod = period
    }
    runMatch(dbPath: argv[1], metallib: argv[2], overlap: overlap,
             retrievalLog: argv.count >= 6 ? argv[4] : nil, numImages: numImages, waitPeriod: waitPeriod)
default:
    die("usage: macsplat-gpu-matcher self-test <metallib> | queries <db> <period> <out> | match <db> <metallib> <overlap> [<retrieval.log> <num_images> [--wait <period>]]")
}
