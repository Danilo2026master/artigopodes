"""
Adaptive Large Neighborhood Search (ALNS) for the Job Shop Scheduling
Problem, over a flat operation-sequence representation.

Algorithm overview
------------------
ALNS (Ropke & Pisinger, 2006) is a ruin-and-recreate metaheuristic. Each
iteration:

1. **Select** one destroy and one repair operator, by roulette wheel over
   adaptive weights (`RouletteWheel`). Operators that recently produced new
   global bests / improvements / accepted solutions get their weights
   increased, so the search learns which operator pairs work for this
   instance.
2. **Destroy**: remove part of the current solution -- here, every
   operation of one or two randomly chosen jobs (`random_destroy`,
   `multiple_destroy`).
3. **Repair**: reinsert the removed operations -- either at the
   makespan-minimizing position one at a time (`greedy_repair`), at a
   uniformly random valid position (`random_repair`), or jointly optimally
   via an OR-Tools CP-SAT model that keeps the other ops' machine orders
   fixed (`cpsat_repair`).
4. **Accept or reject** the candidate via Simulated Annealing: improvements
   are always accepted, a worse candidate with probability
   ``exp(-(new - current) / T)``, with ``T`` decaying geometrically, so the
   search can climb out of local optima early on and settles into
   descent later.

The run stops after a fixed iteration budget (`MaxIterations`) and reports
the best solution ever seen.

Solution representation
-----------------------
A solution is one permutation of operation ids (op id = job_offset[j] + p),
decoded by a single forward list-scheduling pass (`decode_partial_njit`).
Because each job's ops must appear in increasing ``p`` order, any insertion
that keeps that order is feasible -- no cycle check is needed (see
`JSSPSolution`).

This file runs as a script: it parses ``instances/<instance_name>``, builds
the ALNS, runs it at import time and prints the result.
"""

import argparse
from typing import Any, TypeAlias

import numpy as np
from numba import njit
from numpy.typing import NDArray

from alns import ALNS
from alns.accept import SimulatedAnnealing
from alns.select import RouletteWheel
from alns.stop import MaxIterations, MaxRuntime

from pathlib import Path

from ortools.sat.python import cp_model


def start_params(precedence, durations, N, num_jobs, job_num_ops, job_offset):

    job_of = np.empty(N, dtype=np.int64)
    machine_of = np.empty(N, dtype=np.int64)
    duration_of = np.empty(N, dtype=np.float64)
    remaining_work = np.empty(N, dtype=np.float64)

    for j in range(num_jobs):
        ops = job_num_ops[j]
        rem = 0.0
        # fill remaining_work back-to-front so it's "duration of this op + everything after it"
        for p in range(ops - 1, -1, -1):
            idx = job_offset[j] + p
            job_of[idx] = j
            machine_of[idx] = precedence[j][p]
            duration_of[idx] = durations[j][p]
            rem += durations[j][p]
            remaining_work[idx] = rem

    return job_of, machine_of, duration_of, remaining_work

@njit
def construct_solution(job_of, remaining_work,
                        job_offset, job_num_ops, num_jobs, N):
    ready = np.empty(num_jobs, dtype=np.int64)   # no maximo uma op pronta para comecar por job
    ready_count = 0
    job_pos = np.zeros(num_jobs, dtype=np.int64)
    ready = job_offset.copy()
    ready_count = len(ready)

    sequence = np.empty(N, dtype=np.int64)

    for step in range(N): # N = quantidade de operacoes
        weights = np.empty(ready_count, dtype=np.float64)
        total = 0.0
        for i in range(ready_count):
            op = ready[i]
            w = remaining_work[op]
            weights[i] = w
            total += w

        r = np.random.random() * total
        cum = 0.0
        choice_idx = ready_count - 1
        for i in range(ready_count):
            cum += weights[i]
            if r <= cum:
                choice_idx = i
                break

        op = ready[choice_idx]
        sequence[step] = op

        # remove op selecionada da lista de prontos (swap-with-last, O(1))
        ready[choice_idx] = ready[ready_count - 1]
        ready_count -= 1

        j = job_of[op]
        job_pos[j] += 1
        if job_pos[j] < job_num_ops[j]: # se ainda tem ops a serem scheduladas no job
            ready[ready_count] = job_offset[j] + job_pos[j] # adiciona a proxima op do job na lista de ops prontas para comecar
            ready_count += 1

    return sequence

# ============================================================
# JSSP INSTANCE
# ============================================================
#
# Same instance format as alns_jobshop.py, but the SOLUTION representation
# here is the one tabu_jobshop.py/constructive.py use instead: a single
# flat permutation of operation ids (job-major/position-minor: op id =
# job_offset[j] + p), decoded in one forward pass by decode(). Job
# precedence is encoded implicitly -- a job's own op ids must appear in
# increasing p order within the array -- rather than needing an explicit,
# possibly-cyclic per-machine ordering the way alns_jobshop.py's
# machine_seq representation does. See the "SOLUTION REPRESENTATION"
# section below for why this makes every insertion feasible by
# construction, with no cycle/feasibility check needed at all.

# jobs[j] is job j's operations in precedence order, each a (machine, duration) pair.
Jobs: TypeAlias = list[list[tuple[int, int]]]
# (num_machines, num_jobs, jobs), as returned by parse_jssp_robust.
Instance: TypeAlias = tuple[int, int, Jobs]


def parse_jssp_robust(text: str) -> Instance:
    """
    Parse a Taillard/Lawrence-format instance.

    The first non-comment line is ``num_jobs num_machines``; the rest is a
    flat stream of ``machine duration`` pairs, ``num_machines`` pairs per
    job (line breaks are ignored, so wrapped rows parse fine).

    Note the return order is ``(num_machines, num_jobs, jobs)`` -- unlike
    ``surrogate_tabu.utils.parse_jssp_robust``, which returns a dict.
    """
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    header = lines[0].split()
    num_jobs, num_machines = int(header[0]), int(header[1])

    all_nums = []
    for ln in lines[1:]:
        all_nums.extend(map(int, ln.split()))

    jobs = []
    idx = 0
    for _ in range(num_jobs):
        ops = []
        for _ in range(num_machines):
            m, d = all_nums[idx], all_nums[idx + 1]
            ops.append((m, d))
            idx += 2
        jobs.append(ops)

    return num_machines, num_jobs, jobs

_parser = argparse.ArgumentParser(description="ALNS for the JSSP on one instance.")
_parser.add_argument("instance", nargs="?", default="ta10", help="file name under instances/")
_parser.add_argument("--iterations", type=int, default=800, help="ALNS iteration budget")
_parser.add_argument("--seed", type=int, default=12345, help="seed for ALNS and the initial solution")
_parser.add_argument("--cp-time", type=float, default=3, help="CP-SAT time limit (s) per cpsat_repair call")
_parser.add_argument("--cp-workers", type=int, default=6, help="CP-SAT search workers per cpsat_repair call")
_parser.add_argument("--no-cpsat", action="store_true", help="disable the CP-SAT repair operator")
_parser.add_argument("--multi-destroy-min", type=int, default=6,
                     help="multiple_destroy removes a uniform random number of jobs in [min, max]")
_parser.add_argument("--multi-destroy-max", type=int, default=6)
_parser.add_argument("--multi-destroy-frac", type=float, default=0.0,
                     help="multiple_destroy removes at least round(frac * num_jobs) jobs (scales with instance size)")
_parser.add_argument("--cp-time-per-op", type=float, default=0.0,
                     help="cpsat_repair time limit = max(--cp-time, this * number of removed ops)")
_parser.add_argument("--no-cp-hint", action="store_true",
                     help="don't give CP-SAT the greedy repair as a solution hint")
_parser.add_argument("--time-limit", type=float, default=None,
                     help="stop after this many seconds of search instead of after --iterations")
_args = _parser.parse_args()

instance_name = _args.instance
CP_TIME_LIMIT = _args.cp_time
CP_WORKERS = _args.cp_workers

print(instance_name)

text = Path("instances", instance_name).read_text()


N_MACHINES, N_JOBS, JOBS = parse_jssp_robust(text)

instance = parse_jssp_robust(text)


# ============================================================
# NJIT-FRIENDLY INSTANCE ARRAYS
# ============================================================
#
# Flat (per-op, not per-(job, op)) arrays in constructive.py's layout: op id
# = job_offset[j] + p. Every job has N_MACHINES ops here, so job_offset/
# job_num_ops are trivial, but start_params() is reused as-is (not hot-loop
# code) to build remaining_work for construct_solution's MWR weighting.

JOB_NUM_OPS = np.full(N_JOBS, N_MACHINES, dtype=np.int64)
JOB_OFFSET = np.arange(N_JOBS, dtype=np.int64) * N_MACHINES
N_OPS = N_JOBS * N_MACHINES

_PRECEDENCE = [[m for m, d in JOBS[j]] for j in range(N_JOBS)]
_DURATIONS = [[d for m, d in JOBS[j]] for j in range(N_JOBS)]

JOB_OF, MACHINE_OF, DURATION_OF, REMAINING_WORK = start_params(
    _PRECEDENCE, _DURATIONS, N_OPS, N_JOBS, JOB_NUM_OPS, JOB_OFFSET,
)


@njit(cache=True)
def seeded_construct_solution(
    job_of: NDArray[np.int64],
    remaining_work: NDArray[np.float64],
    job_offset: NDArray[np.int64],
    job_num_ops: NDArray[np.int64],
    num_jobs: int,
    N: int,
    seed: int,
) -> NDArray[np.int64]:
    """
    `construct_solution` with a fixed seed.

    Seeding has to happen inside njit code: Numba keeps its own RNG state,
    separate from NumPy's, so ``np.random.seed`` called from plain Python
    would not affect ``construct_solution``'s draws.
    """
    np.random.seed(seed)
    return construct_solution(job_of, remaining_work, job_offset, job_num_ops, num_jobs, N)


# ============================================================
# NJIT CORE
# ============================================================

@njit(cache=True)
def decode_partial_njit(
    sequence: NDArray[np.int64],
    length: int,
    machine_of: NDArray[np.int64],
    duration_of: NDArray[np.float64],
    job_of: NDArray[np.int64],
    num_jobs: int,
    num_machines: int,
) -> float:
    """
    Makespan of the semi-active schedule induced by ``sequence[:length]``.

    Each op starts at ``max(machine_free[m], job_free[j])`` -- as soon as
    both its machine and its job predecessor are free -- and pushes both
    trackers to its end time. O(length).

    Single forward pass over sequence[:length], same recurrence as
    constructive.decode() but bounded to a partial prefix (used while a
    repair operator is still reinserting a removed job's operations) and
    returning only the makespan -- the per-op start/end arrays aren't
    needed for insertion search, so skip allocating/writing them.

    Unlike alns_jobshop.py's schedule_njit, this never needs a fixed-point
    loop or a feasibility flag: sequence[:length] is guaranteed
    precedence-valid by construction (every operator here preserves each
    job's own op ids in increasing p order), so one linear pass always
    produces a real, complete schedule for the ops present.
    """

    machine_free = np.zeros(num_machines, dtype=np.float64)
    job_free = np.zeros(num_jobs, dtype=np.float64)
    makespan = 0.0

    for idx in range(length):
        op = sequence[idx]
        m = machine_of[op]
        j = job_of[op]
        d = duration_of[op]

        start = machine_free[m] if machine_free[m] > job_free[j] else job_free[j]
        end = start + d

        machine_free[m] = end
        job_free[j] = end

        if end > makespan:
            makespan = end

    return makespan


@njit(cache=True)
def insert_at_njit(sequence: NDArray[np.int64], length: int, position: int, op: int) -> None:
    """
    Insert ``op`` at ``position`` in place, shifting ``sequence[position:length]``
    right by one. ``sequence`` must have capacity for ``length + 1`` entries;
    the caller is responsible for incrementing ``length``.
    """
    for k in range(length, position, -1):
        sequence[k] = sequence[k - 1]
    sequence[position] = op


@njit(cache=True)
def remove_at_njit(sequence: NDArray[np.int64], length: int, position: int) -> None:
    """
    Remove the entry at ``position`` in place, shifting the tail left by
    one (inverse of `insert_at_njit`). The caller decrements ``length``.
    """
    for k in range(position, length - 1):
        sequence[k] = sequence[k + 1]


@njit(cache=True)
def remove_job_from_sequence_njit(
    sequence: NDArray[np.int64], length: int, job_of: NDArray[np.int64], job: int
) -> int:
    """
    Delete every op of ``job`` from ``sequence[:length]`` in place.

    Stable two-pointer compaction: the remaining ops keep their relative
    order, so the remaining jobs' precedence and machine orders are
    untouched. Returns the new length.
    """
    write = 0
    for read in range(length):
        op = sequence[read]
        if job_of[op] != job:
            sequence[write] = op
            write += 1
    return write


@njit(cache=True)
def best_insertion_seq_njit(
    sequence: NDArray[np.int64],
    length: int,
    machine_of: NDArray[np.int64],
    duration_of: NDArray[np.float64],
    job_of: NDArray[np.int64],
    op: int,
    min_position: int,
    num_jobs: int,
    num_machines: int,
) -> tuple[int, float]:
    """
    Try every position from min_position (the previous op of this same job
    was just placed there, or one past it -- keeping this job's op ids in
    increasing order) through the end of the array. Every position is
    feasible (see decode_partial_njit's docstring), so this is a plain
    best-of search

    Each candidate is evaluated by temporarily inserting ``op``, decoding
    the partial prefix, and removing it again, so ``sequence`` is left
    unchanged on return. Cost is O((length - min_position) * length).
    Ties keep the earliest position (strict ``<``).

    Returns:
        ``(best_position, best_makespan)`` -- makespan of the partial
        schedule ``sequence[:length + 1]`` with ``op`` inserted there.
    """

    best_position = min_position
    best_makespan = np.inf

    for position in range(min_position, length + 1):

        insert_at_njit(sequence, length, position, op)

        makespan = decode_partial_njit(
            sequence, length + 1, machine_of, duration_of, job_of, num_jobs, num_machines
        )

        if makespan < best_makespan:
            best_makespan = makespan
            best_position = position

        remove_at_njit(sequence, length + 1, position)

    return best_position, best_makespan


# ============================================================
# SOLUTION REPRESENTATION
# ============================================================

class JSSPSolution:
    """
    A solution is one flat permutation of operation ids, `sequence[:length]`
    -- the same representation tabu_jobshop.py/constructive.py use, decoded
    by decode_partial_njit/constructive.decode() in a single forward pass.
    Job precedence lives entirely in array order (job j's op ids must
    appear left-to-right in increasing p order); machine order is just
    whatever relative order that machine's ops happen to have in the array.

    ``sequence`` always has capacity ``N_OPS``; during a destroy/repair
    step ``length < N_OPS`` and only the prefix is meaningful. Destroy
    operators also attach a transient ``removed_jobs: list[int]``
    attribute telling the repair operator what to reinsert.

    Implements the ``objective()`` protocol the ``alns`` package expects
    of a state (lower is better).
    """

    removed_jobs: list[int]

    def __init__(self, sequence: NDArray[np.int64], length: int) -> None:
        self.sequence = sequence
        self.length = length

    def copy(self) -> "JSSPSolution":
        """Deep-copy the sequence buffer (``removed_jobs`` is not carried over)."""
        return JSSPSolution(self.sequence.copy(), self.length)

    def objective(self) -> int:
        """
        The real JSSP makespan. Requires every operation of the instance to
        be present exactly once, in valid per-job precedence order -- a
        partial/buggy state must raise here rather than silently decode a
        meaningless or artificially low makespan.
        """

        if self.length != N_OPS:
            raise ValueError(
                f"Incomplete JSSP schedule: {self.length} of {N_OPS} operations present."
            )

        seen = set()
        last_p = [-1] * N_JOBS

        for idx in range(self.length):
            op = int(self.sequence[idx])

            if op in seen:
                raise ValueError(f"Invalid JSSP schedule: operation {op} appears twice.")
            seen.add(op)

            job = int(JOB_OF[op])
            p = op - int(JOB_OFFSET[job])

            if p <= last_p[job]:
                raise ValueError(
                    f"Invalid JSSP schedule: job {job}'s operations are out of precedence order."
                )
            last_p[job] = p

        makespan = decode_partial_njit(
            self.sequence, self.length, MACHINE_OF, DURATION_OF, JOB_OF, N_JOBS, N_MACHINES
        )

        return int(makespan)


# ============================================================
# INITIAL SOLUTION
# ============================================================

def initial_solution(seed: int = 12345) -> JSSPSolution:
    """
    Constructive-heuristic initial solution, same MWR roulette constructor
    tabu_jobshop.run_tabu_search seeds itself with -- its output is already
    exactly this file's representation, so no conversion is needed at all
    (contrast alns_jobshop.py's initial_solution(), which has to restrict
    this same sequence per machine to build its machine_seq array).
    """

    sequence = seeded_construct_solution(
        JOB_OF, REMAINING_WORK, JOB_OFFSET, JOB_NUM_OPS, N_JOBS, N_OPS, seed,
    )

    return JSSPSolution(sequence, N_OPS)


# ============================================================
# DESTROY OPERATOR 1
# ============================================================

def random_destroy(state: JSSPSolution, rng: np.random.Generator) -> JSSPSolution:
    """
    Randomly remove operations belonging to a randomly
    selected job.

    This is the "destructive" step. Removing a whole job (rather than
    arbitrary ops) frees that job's slot on every machine at once, letting
    the repair operator re-time the job end to end against the others'
    fixed relative order. The removed job id is recorded in
    ``removed_jobs`` for the repair step.
    """

    new_state = state.copy()

    job = int(rng.integers(N_JOBS))

    new_state.length = remove_job_from_sequence_njit(new_state.sequence, new_state.length, JOB_OF, job)

    new_state.removed_jobs = [job]

    return new_state


# ============================================================
# DESTROY OPERATOR 2
# ============================================================

def multiple_destroy(state: JSSPSolution, rng: np.random.Generator) -> JSSPSolution:
    """
    Remove k random jobs: k uniform in [--multi-destroy-min, --multi-destroy-max],
    raised to at least round(--multi-destroy-frac * num_jobs).

    A larger perturbation than `random_destroy`: k distinct jobs (or all
    of them, if the instance has fewer than k) are removed, giving the
    repair step more freedom at the cost of a less local move. Removal
    order is recorded in ``removed_jobs`` and is the order they get
    reinserted.
    """

    new_state = state.copy()

    number_to_remove = min(
        max(int(rng.integers(_args.multi_destroy_min, _args.multi_destroy_max + 1)),
            round(_args.multi_destroy_frac * N_JOBS)),
        N_JOBS,
    )

    jobs = rng.choice(
        N_JOBS,
        size=number_to_remove,
        replace=False
    )

    jobs = [int(job) for job in jobs]

    for job in jobs:
        new_state.length = remove_job_from_sequence_njit(new_state.sequence, new_state.length, JOB_OF, job)

    new_state.removed_jobs = jobs

    return new_state


# ============================================================
# REPAIR OPERATOR 1
# ============================================================

def greedy_repair(state: JSSPSolution, rng: np.random.Generator) -> JSSPSolution:
    """
    Greedy feasible repair.

    For each removed job, its ops are reinserted one at a time in
    precedence order (p = 0, 1, ...), each at the position minimizing the
    partial schedule's makespan (`best_insertion_seq_njit`), searching only
    positions after the job's previously inserted op. This is a myopic
    cheapest-insertion heuristic: each op's placement is optimal given the
    ops already placed, not jointly optimal for the whole job.
    ``rng`` is unused (deterministic), but required by the ALNS operator
    signature.

    Operations are inserted in job precedence order. Unlike
    alns_jobshop.py's greedy_repair, no insertion can ever fail here --
    every position from the previous op's insertion point onward keeps the
    job-order invariant intact, so there's no ValueError/"could not
    feasibly insert" case to guard against at all.
    """

    removed_jobs = getattr(state, "removed_jobs", [])

    new_state = state.copy()

    for job in removed_jobs:

        min_position = 0

        for p in range(N_MACHINES):

            op = job * N_MACHINES + p

            best_position, _ = best_insertion_seq_njit(
                new_state.sequence, new_state.length,
                MACHINE_OF, DURATION_OF, JOB_OF,
                op, min_position, N_JOBS, N_MACHINES,
            )

            insert_at_njit(new_state.sequence, new_state.length, best_position, op)
            new_state.length += 1

            min_position = best_position + 1

    if hasattr(new_state, "removed_jobs"):
        del new_state.removed_jobs

    return new_state


# ============================================================
# REPAIR OPERATOR 2
# ============================================================

def random_repair(state: JSSPSolution, rng: np.random.Generator) -> JSSPSolution:
    """
    Randomized constructive repair: like greedy_repair, inserts operations
    in job precedence order, but picks uniformly at random among the
    valid positions (anywhere from the previous op's insertion point
    onward) instead of always taking the best one. Every such position is
    feasible by construction, so -- unlike alns_jobshop.py's random_repair
    -- there's no separate feasible_insertions() filter needed first.

    Acts as a diversification operator: it rarely improves the makespan by
    itself, but gives Simulated Annealing / the adaptive weights a way to
    escape regions where greedy_repair keeps rebuilding the same solution.
    """

    removed_jobs = getattr(state, "removed_jobs", [])

    new_state = state.copy()

    for job in removed_jobs:

        min_position = 0

        for p in range(N_MACHINES):

            op = job * N_MACHINES + p

            position = min_position + int(rng.integers(new_state.length - min_position + 1))

            insert_at_njit(new_state.sequence, new_state.length, position, op)
            new_state.length += 1

            min_position = position + 1

    return new_state


# ============================================================
# REPAIR OPERATOR 3 (CP-SAT)
# ============================================================

# Integer durations / horizon for CP-SAT (instance durations are integers).
_DURATION_INT = DURATION_OF.astype(np.int64)
_HORIZON = int(_DURATION_INT.sum())


def schedule_starts(sequence: NDArray[np.int64], length: int) -> dict[int, int]:
    """Semi-active start time of each op in ``sequence[:length]`` (same recurrence as `decode_partial_njit`)."""
    machine_free = np.zeros(N_MACHINES, dtype=np.int64)
    job_free = np.zeros(N_JOBS, dtype=np.int64)
    starts = {}
    for idx in range(length):
        op = int(sequence[idx])
        m, j = MACHINE_OF[op], JOB_OF[op]
        s = max(machine_free[m], job_free[j])
        starts[op] = int(s)
        machine_free[m] = job_free[j] = s + _DURATION_INT[op]
    return starts


def cpsat_repair(state: JSSPSolution, rng: np.random.Generator) -> JSSPSolution:
    """
    Exact(ish) repair with OR-Tools CP-SAT.

    The ops still in ``state`` keep their relative order on every machine
    (encoded as chained ``end(a) <= start(b)`` precedences), while the ops of
    the removed jobs are free: they only have to respect job precedence and
    not overlap anything on their machine (``AddNoOverlap``). CP-SAT then
    minimizes the makespan, i.e. it finds the jointly optimal reinsertion of
    all removed jobs (within ``--cp-time`` seconds), instead of the myopic
    op-by-op choice `greedy_repair` makes.

    Unless ``--no-cp-hint`` is set, the greedy repair is used as a solution
    hint, so the result is never worse than greedy when the solver reaches it. The CP schedule is turned
    back into a sequence by sorting ops by start time; decoding that
    sequence semi-actively yields a makespan <= the CP makespan, since it
    preserves all machine and job orders.
    """
    model = cp_model.CpModel()
    start = {}
    end = {}
    intervals_by_machine: list[list[Any]] = [[] for _ in range(N_MACHINES)]

    for op in range(N_OPS):
        d = int(_DURATION_INT[op])
        s = model.NewIntVar(0, _HORIZON, f"s{op}")
        e = model.NewIntVar(0, _HORIZON, f"e{op}")
        iv = model.NewIntervalVar(s, d, e, f"i{op}")
        start[op], end[op] = s, e
        intervals_by_machine[int(MACHINE_OF[op])].append(iv)

    # Job precedence.
    for j in range(N_JOBS):
        base = int(JOB_OFFSET[j])
        for p in range(int(JOB_NUM_OPS[j]) - 1):
            model.Add(end[base + p] <= start[base + p + 1])

    # Fixed machine order of the kept ops.
    last_on_machine = [-1] * N_MACHINES
    for idx in range(state.length):
        op = int(state.sequence[idx])
        m = int(MACHINE_OF[op])
        if last_on_machine[m] >= 0:
            model.Add(end[last_on_machine[m]] <= start[op])
        last_on_machine[m] = op

    # Removed ops may go anywhere on their machine.
    for m in range(N_MACHINES):
        model.AddNoOverlap(intervals_by_machine[m])

    makespan = model.NewIntVar(0, _HORIZON, "makespan")
    for j in range(N_JOBS):
        model.Add(end[int(JOB_OFFSET[j] + JOB_NUM_OPS[j] - 1)] <= makespan)
    model.Minimize(makespan)

    # Hint: greedy repair's schedule (disabled with --no-cp-hint).
    if not _args.no_cp_hint:
        hint = greedy_repair(state, rng)
        hint_starts = schedule_starts(hint.sequence, hint.length)
        for op, s in hint_starts.items():
            model.AddHint(start[op], s)
            model.AddHint(end[op], s + int(_DURATION_INT[op]))
        model.AddHint(makespan, max(s + int(_DURATION_INT[op]) for op, s in hint_starts.items()))

    solver = cp_model.CpSolver()
    n_removed_ops = len(getattr(state, "removed_jobs", [])) * N_MACHINES
    solver.parameters.max_time_in_seconds = max(CP_TIME_LIMIT, _args.cp_time_per_op * n_removed_ops)
    solver.parameters.num_workers = CP_WORKERS
    solver.parameters.random_seed = int(rng.integers(2**31 - 1))
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return greedy_repair(state, rng)  # no solution within the time limit: fall back to greedy

    # Sort by (start, precedence index) -> precedence-valid sequence.
    order = sorted(
        range(N_OPS),
        key=lambda op: (solver.Value(start[op]), op - int(JOB_OFFSET[JOB_OF[op]])),
    )
    return JSSPSolution(np.array(order, dtype=np.int64), N_OPS)


# ============================================================
# ALNS SETUP
# ============================================================

rng = np.random.default_rng(_args.seed)

alns = ALNS(rng)


# Register destroy operators
alns.add_destroy_operator(
    random_destroy,
    name="random_destroy"
)

alns.add_destroy_operator(
    multiple_destroy,
    name="multiple_destroy"
)


# Register repair operators
alns.add_repair_operator(
    greedy_repair,
    name="greedy_repair"
)

alns.add_repair_operator(
    random_repair,
    name="random_repair"
)

if not _args.no_cpsat:
    alns.add_repair_operator(
        cpsat_repair,
        name="cpsat_repair"
    )


# ============================================================
# ACCEPTANCE CRITERION
# ============================================================

initial = initial_solution(_args.seed)

initial_obj = initial.objective()

print("Initial makespan:", initial_obj)


# Simulated annealing allows ALNS to occasionally accept
# worse solutions, helping escape local optima.
# A candidate worse by delta is accepted with probability exp(-delta / T);
# T starts at 10 and is multiplied by 0.995 each iteration until it hits
# 0.1 (after ~920 iterations), after which the search is near-greedy.

accept = SimulatedAnnealing(
    start_temperature=10,
    end_temperature=0.1,
    step=0.995
)


# ============================================================
# OPERATOR SELECTION
# ============================================================

# Operator pairs are drawn with probability proportional to their weights.
# After each iteration the chosen operators' weights are updated as
#   w = decay * w + (1 - decay) * score,
# with score = 10 (new global best), 5 (better than current),
# 2 (accepted), 1 (rejected).

select = RouletteWheel(
    scores=[10, 5, 2, 1],
    decay=0.8,
    num_destroy=2,
    num_repair=2 if _args.no_cpsat else 3
)


# ============================================================
# STOPPING CRITERION
# ============================================================

stop = MaxRuntime(_args.time_limit) if _args.time_limit is not None else MaxIterations(_args.iterations)


# ============================================================
# RUN ALNS
# ============================================================

result = alns.iterate(
    initial,
    select,
    accept,
    stop
)


# ============================================================
# RESULTS
# ============================================================

best = result.best_state

# Final adaptive weights, most effective repair operator first.
# Outcome counts: [new global best, better than current, accepted, rejected].
repair_names = [name for name, _ in alns.repair_operators]
repair_counts = result.statistics.repair_operator_counts
total_weight = float(np.sum(select.repair_weights))

print("\nRepair operator weights (most effective first):")
for idx in np.argsort(-select.repair_weights):
    name = repair_names[idx]
    w = float(select.repair_weights[idx])
    best_n, better_n, accepted_n, rejected_n = repair_counts[name]
    print(
        f"  {name:<15} weight={w:6.3f} ({w / total_weight:6.1%})  "
        f"best={best_n} better={better_n} accepted={accepted_n} rejected={rejected_n}"
    )

print("\nIterations:", len(result.statistics.objectives) - 1)
print("Search time:", f"{result.statistics.total_runtime:.2f}")
print("\nBest makespan:", best.objective())

print("\nMachine sequences:")

for machine in range(N_MACHINES):

    ops_in_order = [op for op in best.sequence[:best.length] if MACHINE_OF[op] == machine]

    print(
        f"M{machine}: ",
        " -> ".join(
            f"J{int(JOB_OF[op])}-O{op - int(JOB_OFFSET[int(JOB_OF[op])])}"
            for op in ops_in_order
        )
    )
