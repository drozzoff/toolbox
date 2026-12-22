# Changelog

## [UNRELEASED]

### Added

- `optimize_for_tracking` flag in `track_multigpu()`. Is invoked in workers after the tracker is built.
- `context_arguments` dict to `track_multigpu()`. Its passed down to the contexts when created by a worker.
- Environment variable `CUPY_SKIP_GPU_DISCOVERY`. When set to 1, GPUs count check in track_multigpu() is skipped. 
- option for the output of register pressure in each worker inside of `track_multigpu()`.

## [0.1.9] - 07-12-2026

### Changed

- Version of xsuite used in images to `0.69.4`.
- Small changes in amd-cupy image.
- Renamed the backend names in `multigpu()`: `opencl` -> `pyopencl` and `cuda` -> `cupy`.

### Fixed

- Versions of ROCM and `amd-cupy` not working with gfx908 on a cluster.

## [0.1.8b] - 02-12-2026

### Added

- Dockerfile to build an image to `cupy` and AMD support.
- Renamed the docker image for consistency

## [0.1.8a] - 01-12-2026

### Changed

- Updated README and documentation

## [0.1.8] - 01-12-2026

### Added

- Dockerfiles to build AMD-opencl and Nvidia-Cuda images that work with GSI GPU cluster.
- Automatic check if tags exist on docker hub. If not builds and pushes the images.

## [0.1.7a] - 30-11-2026

### Changed

- Separated internally the separatrix plotting into a separate file.

### Fixed

- An issue in `get_separatrix_properties()` that was generating division by zero warnings
- Progress bar `get_separatrix_properties()` not working when running from terminal
- An issue in `get_stable_and_unstable_particle()` where vertical and longitudinalcoordinates were 0 when `ion = None`.
- An issue when `max_iterations` is hit and the search state is used as a solution. Now raises `SeparatrixConvergenceError`.
- An issue where snapshots in `track_multigpu()` were saved at too frequently with `checkpoint_every` provided.

## [0.1.7] - 17-11-2026

### Changed

- `get_separatrix_properties()` checks the aperture is one sided by comparing against default value of `UNLIMITED = 1e10`.
- Exit septum aperture in `get_separatrix_properties()` is optional now.
- Modified verbosity in separatrix searches. Intermidiate search stages are displayed only when `verbosity` is >=3.

### Added

- better documentation and new landing page.

## [0.1.6a] - 13-11-2026

### Fixed

- Typo in vram memory check for CUDA.
- Removed `optimise_for_tracking()` from `multigpu.worker()`. It was casuing a crash when doing a tracking with frames

### Added

- The monitor in `track_multigpu()` also saves `charge_ratio`, `mass_ratio`, and `particle_id`.

## [0.1.6] - 12-11-2026

### Added

- Added an option to use CUDA backend for the multi gpu tracking

## [0.1.5] - 09-11-2026

### Changed

- Custom exceptions for the separatrix search are propagated upward.

### Added

- New submodule for the creation of Pool of isolated `xtrack` lines at `toolbox.parallel`.


## [0.1.4b] - 06-11-2026

### Changed

- Better error hanlding in the `get_separatrix_properties()` during optimizations.


## [0.1.4a] - 05-11-2026

### Changed

- Modified the default number of particles
- Updated documentation

## [0.1.4] - 04-11-2026

### Changed

- Modified functions related to separatrix search/properties to accept cached twiss.
- Separatrix search is done using the lost particles.
- `get_separatrix_properties()` is more robust to fails and can be used with optimizers.

### Added

- `ActionSeparatrix` that can be used as action in `xtrack` matching

## [0.1.3] - 03-11-2026

### Added

- A new function `get_separatrix_properties()` that returns the separatrix properties.

### Changed

- Adjusted the API for `get_stable_and_unstable_particle()`
- Separated internally the separatrix search and separatrix geometry

## [0.1.2] - 19-10-2026

### Changed

- Introduced automatic Documentation deployment with MKDocs and GitHub Actions.
- `toolbox.track_multigpu()` now supports tracking with checkpoints.
- `toolbox.multigpu.save_monitor_portion()` now saves `particle_id` and `at_element`

## [0.1.1] - 01-10-2026

### Changed

- Bug fixes in `toolbox.dashboard_profiles`
- `toolbox.visualisation.Plotcontext` now can plot vertical apertures too.
- `toolbox.realign_mad_apertures()` now realigns vertical rectangular apertures too.

## [0.1.0] - 16-09-2026

First version release.