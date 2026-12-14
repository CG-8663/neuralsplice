// build.zig — refract (Qwen4 RFRT, Metal 4) backend build glue.
//
// Imports the upstream refract module verbatim from REFRACT_SRC (pinned
// CerebralCoding/refract@7ee3937b, 0.4.0-experimental): src/root.zig's
// build.zig module `refract`. No forks, no relabels: the worker calls the
// stock Qwen4MetalSession.init -> prefill -> decodeStepGreedy path and the
// stock snapshotState / verifyDraftTokensGreedy / restoreStateTo trio.
//
// Platform: aarch64 Darwin Metal 4. Link with the upstream refract build
// output; this file only names the module and the session entry points.

const std = @import("std");
const refract = @import("refract");

pub const session_init = refract.Qwen4MetalSession.init;
pub const prefill = refract.Qwen4MetalSession.prefill;
pub const decode_step_greedy = refract.Qwen4MetalSession.decodeStepGreedy;