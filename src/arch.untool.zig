// The freestanding Wasm instance has one worker and no hardware cycle counter.
pub const cpu = struct {
    pub fn rdtsc() u64 {
        return 0;
    }
};

pub const smp = struct {
    pub const MAX_CORES = 1;
};
