from collections.abc import Callable
import time
import os
import xobjects as xo
from xobjects.context import XContext
import xtrack as xt
import numpy as np
import pickle as pk
from contextlib import nullcontext
import h5py


def log_worker(t0, device, msg, *, verbose: int = 2):
	if verbose < 2:
		return

	now = time.time() - t0
	print(f"[device = {device}] {now:.6f} s: {msg}", flush = True)

def save_monitor_portion(
	output: h5py.File,
	monitor: xt.ParticlesMonitor,
	context: XContext,
	*,
	portion_index: int,
	portion_start: int,
	record_every: int,
	num_snapshots: int
	):
	"""
	Dumps `xt.ParticlesMonitor` data into an existing `"h5"` file. Saves the following
	particles info into HDF5 file:
	```python
	{
		"particle_id",
		"x",
		"px",
		"y",
		"py",
		"zeta",
		"delta",
		"at_turn",
		"at_element",
		"state"
	}
	```
	Since its possible the tracking on the gpu is split into multiple chunks 
	of turns to keep the memory below the limit, multiple monitors might be used 
	to dump the data for 1 gpu.

	Parameters
	----------
	output
		Output file. Must be already created one
	monitor
		Monitor to save
	context
		Context the monitor exists at
	portion_index
		Portion id
	portion_start
		Initial turn of the recorded data
	record_every
		Defines how frequently the monitor recorded the data
	num_snapshots
		Number of snapshots in the monitor memory
	"""
	group = output.create_group(f"portions/{portion_index:06d}")

	turns = portion_start + np.arange(num_snapshots, dtype = np.int64) * record_every

	group.create_dataset("turns", data = turns)

	_fields = (
		"particle_id", 
		"x", "px", "y", "py", "zeta", "delta", 
		"at_turn", "at_element", "state"
	)

	for field in _fields:
		context_array = getattr(monitor, field)

		host_array = context.nparray_from_context_array(context_array)[..., 0]

		host_array = host_array.reshape(num_snapshots, -1)

		group.create_dataset(
			field,
			data = host_array,
			compression = "lzf",
			shuffle = True
		)

	group.attrs["record_every"] = record_every
	group.attrs["start_at_turn"] = portion_start
	group.attrs["num_snapshots"] = num_snapshots
	group.attrs["particle_id_start"] = int(monitor.part_id_start)
	group.attrs["particle_id_end"] = int(monitor.part_id_end)

def split_turns(
	num_turns: int, 
	turns_budget: int | None = None, 
	checkpoint_every: int | None = None
	) -> list[int]:
	"""
	Parameters
	----------
	num_turns
		Total number of turns
	turns_budget
		Number of turns that fit into the gpu memory limit
	checkpoint_every
		The number of turns between the tracking checkpoint is saved.
	"""
	if checkpoint_every is None:
		checkpoint_every = num_turns + 1

	if turns_budget is None:
		turns_budget = num_turns + 1

	tracked_turns = 0
	until_checkpoint = checkpoint_every
	portions = []

	while tracked_turns < num_turns:
		remaining_turns = num_turns - tracked_turns
		tracked_now = min(min(turns_budget, until_checkpoint), remaining_turns)

		until_checkpoint -= tracked_now

		if until_checkpoint == 0:
			until_checkpoint = checkpoint_every

		portions.append(tracked_now)
		tracked_turns += tracked_now

	return portions

def create_context(backend, device, context_arguments: dict):
	if backend == "pyopencl":
		return xo.ContextPyopencl(device = device, **context_arguments)

	if backend == "cupy":
		return xo.ContextCupy(device = device, **context_arguments)

	raise ValueError(f"Unknown GPU backend {backend}")

def worker(
	build_line: Callable[[], xt.Line],
	device: str | int,
	num_turns: int,
	folder: str,
	backend: str = "pyopencl",
	optimize_for_tracking: bool = False,
	context_arguments: dict | None = None,
	verbose: int = 0,
	record_every: int | None = None,
	checkpoint_every: int | None = None,
	monitor_budget: int | None = None,
	checkpoints_folder: str | None = None
	):
	"""
	If `record_every` is provided, the worker uses `xt.ParticlesMonitor` to
	record the data. The worker splits the total number of turns into multiple chunks
	of turns, so the memory the monitor occupies remains below the **limit**. 

	The limit is either given as an argument or is allocated around 20% of avaliable vram.

	When `checkpoint_every` is specified, dumps the `Particles` object back to the user 
	specified fodler every `checkpoint_every` number of turns. Its purpose is to provide a
	backup option if the tracking fails for some reason.

	Parameters
	----------
	build_line
		Function that expands the line
	device
		Name of the GPU device for the context
	num_turns
		Number of turns to track the particles
	folder
		Name of the folder to read/write the particles' data. Typically is temporarily
		created folder provided by `track_multigpu()` automatically.
	backend
		Which backend to use. Can be either 
		- `"pyopencl"`: for PyOpenCL
		- `"cupy"`: for CuPy.
		Both work for Nvidia and AMD.
	optimize_for_tracking
		If `True` invokes `optimize_for_tracking()` on the line after the tracker is built.
	context_arguments
		If provided, are passed to the contexts when created.
	verbose
		If `varbose > 1` prints the output from the worker
	record_every
		If provided will record the coordinates with `xt.ParticlesMonitor`
	checkpoint_every
		If provided, saves the particles object from the worker every given number of
		turns into the user space. Could be used as backup option, when the tracking
		can be interrupted. 
		**`checkpoint_every` is expected to be a multiple of `record_every`**.
	monitor_budget
		Memory budget in bytes for the memory the `xt.ParticlesMonitor` is
		allowed to occupy.
	checkpoints_folder
		Folder on the user side to store the latest checkpoint of the tracked `Particles`
		object. Is required when `checkpoint_every` is specified.
	"""
	t0 = time.time()

	default_track_kwargs = {
		"time": True,
		"turn_by_turn_monitor": False,
		"with_progress": verbose > 1
	}

	log_worker(t0, device, "Created tracking configureation", verbose = verbose)

	context_kwargs = context_arguments if context_arguments is not None else {}
	current_context = create_context(backend, device, context_kwargs)
	log_worker(
		t0,
		device,
		f"Created {backend} context with arguments {context_kwargs}",
		verbose = verbose
	)

	line_to_track = build_line()
	log_worker(t0, device, "Created a line", verbose = verbose)

	line_to_track.build_tracker(_context = current_context)

	if optimize_for_tracking:
		line_to_track.optimize_for_tracking(verbose = verbose > 1)

	if verbose > 1:
		kernel, _ = line_to_track.tracker.get_track_kernel_and_data_for_present_config()
		raw_kernel = kernel.function

		log_worker(
			t0,
			device,
			f"|KERNEL| "\
			f"Registers: {raw_kernel.num_regs}; "\
			f"Local memory: {raw_kernel.local_size_bytes} B/thread; "\
			f"Shared memory: {raw_kernel.shared_size_bytes} B/block"
		)

	log_worker(t0, device, "Built tracker", verbose = verbose)

	ctx2np = current_context.nparray_from_context_array

	with open(os.path.join(folder, f"in_beam_chunk_{device}.pkl"), 'rb') as fid:
		beam_chunk = xt.Particles.from_dict(pk.load(fid), _context = current_context)

		ids = ctx2np(beam_chunk.particle_id)

		mask_active = ctx2np(beam_chunk.state) > 0

		active_turns = np.unique(ctx2np(beam_chunk.at_turn)[mask_active])

		if len(active_turns) == 0:
			raise ValueError(
				f"[device = {device}] "
				"The provided beam is already lost"
			)
		elif len(active_turns) != 1:
			raise ValueError(
				f"[device = {device}] "
				"Active particles do not start at the same turn"
			)
			
		particle_id_range = np.min(ids), np.max(ids) + 1

		absolute_turn = int(active_turns[0])

	log_worker(t0, device, "Created particle beam", verbose = verbose)

	turns_budget = None

	if record_every:
		if monitor_budget is None and backend == "pyopencl":
			monitor_budget = min(
				int(0.20 * current_context.device.global_mem_size),
				int(0.80 * current_context.device.max_mem_alloc_size)
			)
		
		if monitor_budget is None and backend == "cupy":
			cp = current_context.nplike_lib
			free_mem, total_mem = cp.cuda.runtime.memGetInfo()

			monitor_budget = int(0.2 * free_mem)

		bytes_per_record = sum(
			field_type._size
			for field_type, _ in xt.Particles.per_particle_vars
		)

		bytes_per_snapshot = beam_chunk._capacity * bytes_per_record

		# number of snapshots that can be done for the specified budget 
		snapshots_budget = monitor_budget // bytes_per_snapshot

		if snapshots_budget < 1:
			raise MemoryError(
				"A single particle snapshot does not fit inside"
				f"The monitor budget of {monitor_budget / 2**30:.2f} GiB"
			)

		# number of turns that fit into the specified monitor budget
		turns_budget = snapshots_budget * record_every

	needs_splitting = (record_every is not None) or (checkpoint_every is not None)

	if not needs_splitting:
		# default tracking without memory balancing or checkpoints
		line_to_track.track(
			particles = beam_chunk, 
			num_turns = num_turns,
			**default_track_kwargs
		)
	else:
		turns_split = split_turns(num_turns, turns_budget, checkpoint_every)

		monitor_filename = os.path.join(folder, f"particle_monitor_{device}.h5")

		output_context = (
			h5py.File(monitor_filename, "w")
			if record_every is not None
			else nullcontext(None)
		)

		tracked_turns = 0
		checkpoint_id = 0
		
		with output_context as output:
			if output is not None:
				metadata = output.create_group("particles_metadata")

				metadata.create_dataset(
					"particle_id", 
					data = ctx2np(beam_chunk.particle_id)
				)

				metadata.create_dataset(
					"charge_ratio", 
					data = ctx2np(beam_chunk.charge_ratio)
				)

				metadata.create_dataset(
					"mass_ratio", 
					data = ctx2np(beam_chunk.mass_ratio)
				)

				output.attrs["q0"] = float(beam_chunk.q0)
				output.attrs["mass0"] = float(beam_chunk.mass0)

			recording_origin = absolute_turn

			for portion_index, num_turns_portion in enumerate(turns_split):
				monitor = False

				if record_every is not None:

					portion_end = absolute_turn + num_turns_portion
					first_snapshot = absolute_turn + (recording_origin - absolute_turn) % record_every
					n_repetitions = len(range(first_snapshot, portion_end, record_every))

					if n_repetitions:
						monitor = xt.ParticlesMonitor(
							_context = current_context,
							particle_id_range = particle_id_range,
							start_at_turn = first_snapshot,
							stop_at_turn = first_snapshot + 1,
							repetition_period = record_every,
							n_repetitions = n_repetitions,
							auto_to_numpy = False
							)
				
				default_track_kwargs["turn_by_turn_monitor"] = monitor

				line_to_track.track(
					particles = beam_chunk, 
					num_turns = num_turns_portion,
					**default_track_kwargs
				)
				log_worker(
					t0, 
					device, 
					f"Portion {portion_index} | Finished tracking | Track time = {line_to_track.time_last_track}", 
					verbose = verbose
				)

				if monitor is not False:
					save_monitor_portion(	
						output,
						monitor, 
						current_context,
						portion_index = portion_index,
						portion_start = first_snapshot,
						record_every = record_every,
						num_snapshots = n_repetitions
					)
					log_worker(
						t0, 
						device, 
						f"Portion {portion_index} | Monitor data saved", 
						verbose = verbose
					)

					default_track_kwargs["turn_by_turn_monitor"] = False
					line_to_track.tracker.record_last_track = None
					del monitor

				absolute_turn += num_turns_portion
				tracked_turns += num_turns_portion

				if checkpoint_every and (tracked_turns % checkpoint_every == 0):
					# transfering the particles object back to the user
					with open(os.path.join(checkpoints_folder, f"checkpoint_{device}_{checkpoint_id:06d}.pkl"), 'wb') as fid:
						pk.dump(beam_chunk.to_dict(), fid)

					log_worker(
						t0, 
						device, 
						f"Checkpoint {checkpoint_id} | Saved | Turn = {absolute_turn}", 
						verbose = verbose
					)
					checkpoint_id += 1

	log_worker(t0, device, f"Finished tracking", verbose = verbose)

	with open(os.path.join(folder, f"out_beam_chunk_{device}.pkl"), 'wb') as fid:
		pk.dump(beam_chunk.to_dict(), fid)
	
	log_worker(t0, device, "Saved the chunk of the beam", verbose = verbose)