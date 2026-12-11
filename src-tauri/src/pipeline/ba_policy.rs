//! Application BA scope, independent of frame sampling and training recipes.
//! Missing versions retain the old per-route scope, not today's defaults.
use crate::error::{Result, SplatError};

pub const VERSION: u32 = if cfg!(feature = "sfm-ba-150-pruned-fast-local-default") {
    8
} else if cfg!(feature = "sfm-ba-150-pruned-fast-default") {
    7
} else if cfg!(feature = "sfm-ba-130-pruned-default") {
    6
} else if cfg!(feature = "sfm-ba-130-default") {
    5
} else if cfg!(feature = "sfm-ba-scoped") {
    4
} else if cfg!(feature = "sfm-ba-130") {
    3
} else if cfg!(feature = "sfm-ba-120") {
    2
} else {
    1
};

/// The persisted policy, not today's build flags, determines both growth triggers.
pub(crate) fn growth_ratio(
    version: Option<u32>,
    ordinary_visual_ceres: bool,
) -> Result<Option<&'static str>> {
    match version {
        None | Some(1) => Ok(None),
        Some(2) => Ok(Some("1.20")),
        // The original pilot (v3) and the released all-route schedule (v5)
        // use the same ratios, but retain distinct creation identities.
        // v6 (Mac-Splat) keeps the v5 triggers and only adds redundant-point
        // pruning in global BA (see `prunes_redundant_points`).
        Some(3 | 5 | 6) => Ok(Some("1.30")),
        // v7 (Mac-Splat): global BA every 50% growth instead of 30%, see `global_max_refinements`.
        // v8 keeps v7's triggers and adds one local refinement pass, see `local_max_refinements`.
        Some(7 | 8) => Ok(Some("1.50")),
        Some(4) => Ok(ordinary_visual_ceres.then_some("1.30")),
        Some(_) => Err(SplatError::UnsupportedEngine(
            "Unsupported saved bundle-adjustment policy".into(),
        )),
    }
}

/// v6 adds `--Mapper.ba_global_ignore_redundant_points3D 1`. Measured on the
/// 904-frame Test.mp4 baseline (Apple M5): mapper 1,985 s -> 1,224 s, all 904
/// images registered, mean reprojection error 0.5275 -> 0.5291 px, mean pose
/// rotation difference 0.043 deg. Saved v1-v5 tasks never receive it.
pub(crate) fn prunes_redundant_points(version: Option<u32>) -> bool {
    matches!(version, Some(6 | 7 | 8))
}

/// v7 also caps the iterative global refinement at 2 passes (COLMAP default 5). With the 1.50 growth ratio,
/// measured by offline replay on the 904-frame Test.mp4 database (benchmark #17, Apple M5): mapper 1,286 s ->
/// 864 s, all 904 images registered, 224,121 vs 222,859 points, mean reprojection error 0.5317 -> 0.5305 px,
/// pose difference max 0.14 deg / 0.20% of scene extent.
pub(crate) fn global_max_refinements(version: Option<u32>) -> Option<&'static str> {
    matches!(version, Some(7 | 8)).then_some("2")
}

/// v8 also caps the local BA refinement at 1 pass (COLMAP default 2). On top of v7, measured by offline replay on
/// the 904-frame Test.mp4 database (benchmark #21, Apple M5): mapper 864 s -> 651 s, all 904 images registered,
/// 223,619 vs 224,121 points, mean reprojection error 0.5305 -> 0.5290 px, pose difference from v7 max 0.022 deg /
/// 0.031% of scene extent.
pub(crate) fn local_max_refinements(version: Option<u32>) -> Option<&'static str> {
    (version == Some(8)).then_some("1")
}

pub fn shared_scope(version: Option<u32>) -> Result<bool> {
    growth_ratio(version, false).map(|_| version.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_is_opt_in_for_saved_work_and_never_guesses_future_versions() {
        assert!(!shared_scope(None).unwrap());
        assert!(shared_scope(Some(VERSION)).unwrap());
        assert!(shared_scope(Some(0)).is_err());
        assert!(shared_scope(Some(4)).unwrap());
        assert!(shared_scope(Some(5)).unwrap());
        assert!(shared_scope(Some(6)).unwrap());
        assert!(shared_scope(Some(7)).unwrap());
        assert!(shared_scope(Some(8)).unwrap());
        assert!(shared_scope(Some(9)).is_err());
        for eligible in [false, true] {
            assert_eq!(growth_ratio(None, eligible).unwrap(), None);
            assert_eq!(growth_ratio(Some(1), eligible).unwrap(), None);
            assert_eq!(growth_ratio(Some(2), eligible).unwrap(), Some("1.20"));
            assert_eq!(growth_ratio(Some(3), eligible).unwrap(), Some("1.30"));
            assert_eq!(growth_ratio(Some(5), eligible).unwrap(), Some("1.30"));
            assert_eq!(growth_ratio(Some(6), eligible).unwrap(), Some("1.30"));
            assert_eq!(growth_ratio(Some(7), eligible).unwrap(), Some("1.50"));
            assert_eq!(growth_ratio(Some(8), eligible).unwrap(), Some("1.50"));
        }
        assert_eq!(growth_ratio(Some(4), false).unwrap(), None);
        assert_eq!(growth_ratio(Some(4), true).unwrap(), Some("1.30"));
        for version in [None, Some(1), Some(2), Some(3), Some(4), Some(5)] {
            assert!(!prunes_redundant_points(version));
        }
        assert!(prunes_redundant_points(Some(6)));
        assert!(prunes_redundant_points(Some(7)));
        assert!(prunes_redundant_points(Some(8)));
        for version in [None, Some(1), Some(2), Some(3), Some(4), Some(5), Some(6)] {
            assert_eq!(global_max_refinements(version), None);
        }
        assert_eq!(global_max_refinements(Some(7)), Some("2"));
        assert_eq!(global_max_refinements(Some(8)), Some("2"));
        for version in [None, Some(1), Some(2), Some(3), Some(4), Some(5), Some(6), Some(7)] {
            assert_eq!(local_max_refinements(version), None);
        }
        assert_eq!(local_max_refinements(Some(8)), Some("1"));
        assert_eq!(VERSION, 8);
    }
}
