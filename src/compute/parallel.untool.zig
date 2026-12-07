pub const Job = struct {
    run: *const fn (job: *Job, worker: usize, first: usize, end: usize) void,
    n: usize,
    chunk: usize = 1,
    next: usize = 0,
};

pub fn workers() usize {
    return 1;
}

pub fn run(job: *Job) void {
    while (job.next < job.n) {
        const first = job.next;
        job.next += job.chunk;
        job.run(job, 0, first, @min(job.next, job.n));
    }
}
