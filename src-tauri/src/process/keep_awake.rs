//! Mac-Splat: keep the Mac from idle-sleeping while a generation runs.
//!
//! A generation takes hours. Without a power assertion macOS idle-sleeps and the
//! run simply pauses (measured: the 0.9.0 baseline spent ~2,000 s asleep, a later
//! Brush run ~1,140 s). `caffeinate -i` prevents idle system sleep and `-s`
//! also blocks maintenance/system sleep while on AC power. The display may still
//! sleep, and closing the lid still sleeps the Mac. `-w <pid>` makes caffeinate
//! exit by itself if this process dies, so nothing leaks.

/// Holds the assertion until dropped. Failure to acquire is logged and ignored.
pub struct KeepAwake {
    #[cfg(target_os = "macos")]
    child: Option<std::process::Child>,
}

impl KeepAwake {
    pub fn acquire() -> Self {
        #[cfg(target_os = "macos")]
        {
            let child = std::process::Command::new("/usr/bin/caffeinate")
                .args(["-i", "-s", "-w", &std::process::id().to_string()])
                .stdin(std::process::Stdio::null())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn();
            match child {
                Ok(child) => Self { child: Some(child) },
                Err(e) => {
                    tracing::warn!("keep-awake: could not start caffeinate: {e}");
                    Self { child: None }
                }
            }
        }
        #[cfg(not(target_os = "macos"))]
        Self {}
    }

    #[cfg(test)]
    fn is_held(&self) -> bool {
        #[cfg(target_os = "macos")]
        return self.child.is_some();
        #[cfg(not(target_os = "macos"))]
        false
    }
}

impl Drop for KeepAwake {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        if let Some(mut child) = self.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    fn assertion_listed(pid: u32) -> bool {
        let out = std::process::Command::new("/usr/bin/pmset").args(["-g", "assertions"]).output().unwrap();
        String::from_utf8_lossy(&out.stdout)
            .lines()
            .any(|l| l.contains(&format!("pid {pid}(caffeinate)")) && l.contains("PreventUserIdleSystemSleep"))
    }

    #[test]
    fn holds_idle_sleep_assertion_until_dropped() {
        let guard = KeepAwake::acquire();
        assert!(guard.is_held());
        let pid = guard.child.as_ref().unwrap().id();
        // caffeinate registers its assertion asynchronously after spawn.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !assertion_listed(pid) && std::time::Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        assert!(assertion_listed(pid), "caffeinate assertion not visible in pmset");
        drop(guard);
        assert!(!assertion_listed(pid));
    }
}
