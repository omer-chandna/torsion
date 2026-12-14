//! Loader for the optional CUDA plugin (`torsion_cuda`).
//!
//! The main binary never links CUDA. The plugin is a shared library built next to
//! the executable (cargo feature `cuda`) and loaded here by absolute path.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
#[cfg(windows)]
use std::sync::OnceLock;

use libloading::Library;

use crate::EXPECTED_ABI_VERSION;

/// The CUDA toolkit `bin` folder recorded at build time (holds cuBLAS on Windows).
/// `None` unless built with the `cuda` feature.
pub const CUDA_BIN_DIR: Option<&str> = option_env!("TORSION_CUDA_BIN_DIR");

/// The cargo profile folder this build copied the plugin into. Test executables
/// live below it (not beside the plugin), so `load` falls back to it for them.
const BUILD_PLUGIN_DIR: Option<&str> = option_env!("TORSION_CUDA_PLUGIN_DIR");

/// Why the CUDA plugin could not be loaded.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginError {
    /// This build of Torsion was made without the `cuda` feature.
    NotBuilt,
    /// The plugin library does not exist at this path.
    NotFound(PathBuf),
    /// The operating system refused to load the library (missing cuBLAS, no driver, ...).
    Load { path: PathBuf, reason: String },
    /// The plugin speaks a different ABI version than this host.
    Abi { found: u32, expected: u32 },
}

impl fmt::Display for PluginError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotBuilt => f.write_str(
                "this Torsion build has no CUDA support (built without the `cuda` feature)",
            ),
            Self::NotFound(p) => write!(f, "CUDA plugin not found at {}", p.display()),
            Self::Load { path, reason } => {
                write!(f, "could not load CUDA plugin {}: {reason}", path.display())
            }
            Self::Abi { found, expected } => {
                write!(f, "CUDA plugin ABI {found}, expected {expected}")
            }
        }
    }
}

impl std::error::Error for PluginError {}

/// A loaded `torsion_cuda` plugin.
///
/// The library is reference counted: anything obtained from it (engine
/// descriptors, function pointers) must hold a clone of `lib`, because the plugin
/// must never be unloaded while such a thing is alive.
#[derive(Debug, Clone)]
pub struct CudaPlugin {
    pub(crate) lib: Arc<Library>,
    path: PathBuf,
}

impl CudaPlugin {
    /// Loads the plugin from the folder holding the running executable. An
    /// executable inside this build's own cargo profile folder (a test binary) may
    /// also use the plugin copied there.
    pub fn load() -> Result<Self, PluginError> {
        if !cfg!(feature = "cuda") {
            return Err(PluginError::NotBuilt);
        }
        let exe = std::env::current_exe().map_err(|e| PluginError::Load {
            path: PathBuf::new(),
            reason: format!("cannot locate the running executable: {e}"),
        })?;
        let dir = exe.parent().unwrap_or(Path::new("."));
        match Self::load_from(dir) {
            // A test binary lives below the profile folder, not beside the plugin copy.
            // Never probe the same folder twice: otherwise report the first miss.
            Err(PluginError::NotFound(first)) => match BUILD_PLUGIN_DIR.map(Path::new) {
                Some(build_dir) if build_dir != dir && exe.starts_with(build_dir) => {
                    Self::load_from(build_dir)
                }
                _ => Err(PluginError::NotFound(first)),
            },
            other => other,
        }
    }

    /// Loads the plugin from `dir`, by absolute path.
    pub fn load_from(dir: &Path) -> Result<Self, PluginError> {
        let path = dir.join(libloading::library_filename("torsion_cuda"));
        let path = std::path::absolute(&path).unwrap_or(path);
        if !path.is_file() {
            return Err(PluginError::NotFound(path));
        }
        let lib = open(&path).map_err(|e| PluginError::Load {
            path: path.clone(),
            reason: e.to_string(),
        })?;
        // SAFETY: the symbol is a plain `uint32_t (*)(void)` by contract.
        let found = unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn() -> u32> = lib
                .get(b"torsion_plugin_abi_version\0")
                .map_err(|e| PluginError::Load {
                    path: path.clone(),
                    reason: e.to_string(),
                })?;
            f()
        };
        if found != EXPECTED_ABI_VERSION {
            return Err(PluginError::Abi {
                found,
                expected: EXPECTED_ABI_VERSION,
            });
        }
        Ok(Self {
            lib: Arc::new(lib),
            path,
        })
    }

    /// The engines the plugin provides. Each descriptor keeps the plugin loaded.
    pub fn engines(&self) -> Vec<crate::engine::EngineDesc> {
        crate::engine::plugin_engines(&self.lib)
    }

    /// Absolute path the plugin was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }
}

/// Windows: only the plugin's own folder, System32 and the recorded CUDA `bin`
/// folder are searched, so a planted DLL in the current directory or on PATH is
/// never loaded (same hardening as the nvcuda load in `torsion-hw`).
#[cfg(windows)]
fn open(path: &Path) -> Result<Library, libloading::Error> {
    use libloading::os::windows::{
        LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR, LOAD_LIBRARY_SEARCH_SYSTEM32,
        LOAD_LIBRARY_SEARCH_USER_DIRS, Library as WinLibrary,
    };
    use std::os::windows::ffi::OsStrExt;

    unsafe extern "system" {
        fn AddDllDirectory(new_directory: *const u16) -> *mut std::ffi::c_void;
    }

    // The CUDA bin folder is registered once per process, not on every load.
    static BIN_DIR_REGISTERED: OnceLock<bool> = OnceLock::new();
    let mut flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_SYSTEM32;
    let registered = *BIN_DIR_REGISTERED.get_or_init(|| {
        let Some(bin) = CUDA_BIN_DIR else {
            return false;
        };
        let wide: Vec<u16> = Path::new(bin)
            .as_os_str()
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        // SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the call.
        !unsafe { AddDllDirectory(wide.as_ptr()) }.is_null()
    });
    if registered {
        flags |= LOAD_LIBRARY_SEARCH_USER_DIRS;
    }
    // SAFETY: loading the plugin runs its initialisers; it is our own build artifact.
    unsafe { WinLibrary::load_with_flags(path, flags) }.map(Library::from)
}

#[cfg(not(windows))]
fn open(path: &Path) -> Result<Library, libloading::Error> {
    // SAFETY: loading the plugin runs its initialisers; it is our own build artifact.
    unsafe { Library::new(path) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn load_reports_not_built_without_feature() {
        assert_eq!(CudaPlugin::load().unwrap_err(), PluginError::NotBuilt);
    }

    #[test]
    fn load_names_missing_library() {
        let dir = tempfile::tempdir().unwrap();
        let expected = dir
            .path()
            .join(libloading::library_filename("torsion_cuda"));
        assert_eq!(
            CudaPlugin::load_from(dir.path()).unwrap_err(),
            PluginError::NotFound(expected)
        );
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn plugin_engine_list_is_empty_until_qwen35_lands() {
        let plugin = CudaPlugin::load().expect("torsion_cuda plugin loads");
        assert!(plugin.engines().is_empty());
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn plugin_selftest_adds_vectors() {
        let plugin = CudaPlugin::load().expect("torsion_cuda plugin loads");
        let n = 1000;
        let mut out = vec![0i32; n];
        // SAFETY: the export writes `n` ints to `out`, which holds `n`.
        let rc = unsafe {
            let f: libloading::Symbol<unsafe extern "C" fn(i32, *mut i32) -> i32> =
                plugin.lib.get(b"torsion_cuda_selftest\0").unwrap();
            f(n as i32, out.as_mut_ptr())
        };
        assert_eq!(rc, 0, "cuda error code");
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v, 3 * i as i32);
        }
    }
}
