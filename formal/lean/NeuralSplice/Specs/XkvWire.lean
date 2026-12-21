import NeuralSplice.Specs.Chunks

/- xkv/wire.py: XKV1 binary wire framing and recognizer specification.
   Formalizes the 24-byte FRAME header allowlist, pre-read payload_len caps,
   IEEE 802.3 CRC-32 check, strict DESC · TOKENS? · (CHUNK | STATE)* · END
   outer frame automaton, 16-byte CHUNK_HEAD and 8-byte STATE_HEAD bounds,
   cavity/overlap-free per-layer tiling via NeuralSplice.Chunks.tiles,
   recurrent state completeness, and zero-trailing-bytes enforcement. -/
namespace NeuralSplice.XkvWire

abbrev frameHeaderSize : Nat := 24
abbrev chunkHeadSize : Nat := 16
abbrev stateHeadSize : Nat := 8
abbrev maxDescriptorBytes : Nat := 1048576

def magicBytes : List UInt8 := [0x58, 0x4B, 0x56, 0x31] -- "XKV1"

inductive FType where
  | descriptor
  | tokens
  | chunk
  | endFrame
  | state
  deriving DecidableEq, Repr

def FType.toUInt8 : FType → UInt8
  | .descriptor => 1
  | .tokens => 2
  | .chunk => 3
  | .endFrame => 4
  | .state => 5

def FType.ofUInt8 : UInt8 → Option FType
  | 1 => some .descriptor
  | 2 => some .tokens
  | 3 => some .chunk
  | 4 => some .endFrame
  | 5 => some .state
  | _ => none

inductive WireFormat where
  | f32
  | f16
  | bf16
  | f8e4m3
  | q8_0
  | mlxAffine (groupSize bits scaleBytes : Nat)
  deriving DecidableEq, Repr

def payloadBytes (fmt : WireFormat) (h t d : Nat) : Nat :=
  let n := h * t * d
  match fmt with
  | .f32 => n * 4
  | .f16 => n * 2
  | .bf16 => n * 2
  | .f8e4m3 => n + 4 * h
  | .q8_0 => (n / 32) * 34
  | .mlxAffine g bits sb => (n * bits) / 8 + 2 * (n / g) * sb

structure StreamConfig where
  nLayer : Nat
  nHeadKv : Nat
  headDim : Nat
  headDimV : Nat
  nTokens : Nat
  wireStart : Nat
  kFmt : WireFormat
  vFmt : WireFormat
  layerFormats : List (WireFormat × WireFormat) := []
  stateLayers : List Nat := []
  stateSpecs : List (Nat × Nat) := [] -- (kindId, tensorByteLen)
  deriving DecidableEq, Repr

def StreamConfig.dimFor (cfg : StreamConfig) (which : Nat) : Nat :=
  if which == 0 then cfg.headDim else cfg.headDimV

def StreamConfig.layerFormat (cfg : StreamConfig) (which layer : Nat) : WireFormat :=
  match cfg.layerFormats[layer]? with
  | some (kf, vf) => if which == 0 then kf else vf
  | none => if which == 0 then cfg.kFmt else cfg.vFmt

def StreamConfig.maxPayload (cfg : StreamConfig) : Nat :=
  let tokMax := 4 * cfg.nTokens
  let nLayersToCheck := if cfg.layerFormats.isEmpty then 1 else cfg.layerFormats.length
  let chunkMax := (List.range nLayersToCheck).foldl (fun acc i =>
    let kSize := chunkHeadSize + payloadBytes (cfg.layerFormat 0 i) cfg.nHeadKv cfg.nTokens cfg.headDim
    let vSize := chunkHeadSize + payloadBytes (cfg.layerFormat 1 i) cfg.nHeadKv cfg.nTokens cfg.headDimV
    max acc (max kSize vSize)) tokMax
  cfg.stateSpecs.foldl (fun acc (_, bytes) => max acc (stateHeadSize + bytes)) chunkMax

def writeU16LE (v : UInt16) : List UInt8 :=
  let n := v.toNat
  [UInt8.ofNat (n % 256), UInt8.ofNat ((n / 256) % 256)]

def readU16LE (b0 b1 : UInt8) : UInt16 :=
  UInt16.ofNat (b0.toNat + b1.toNat * 256)

def writeU32LE (v : UInt32) : List UInt8 :=
  let n := v.toNat
  [ UInt8.ofNat (n % 256)
  , UInt8.ofNat ((n / 256) % 256)
  , UInt8.ofNat ((n / 65536) % 256)
  , UInt8.ofNat ((n / 16777216) % 256) ]

def readU32LE (b0 b1 b2 b3 : UInt8) : UInt32 :=
  UInt32.ofNat (b0.toNat + b1.toNat * 256 + b2.toNat * 65536 + b3.toNat * 16777216)

def writeU64LE (v : UInt64) : List UInt8 :=
  let n := v.toNat
  [ UInt8.ofNat (n % 256)
  , UInt8.ofNat ((n / 256) % 256)
  , UInt8.ofNat ((n / 65536) % 256)
  , UInt8.ofNat ((n / 16777216) % 256)
  , UInt8.ofNat ((n / 4294967296) % 256)
  , UInt8.ofNat ((n / 1099511627776) % 256)
  , UInt8.ofNat ((n / 281474976710656) % 256)
  , UInt8.ofNat ((n / 72057594037927936) % 256) ]

def readU64LE (b0 b1 b2 b3 b4 b5 b6 b7 : UInt8) : UInt64 :=
  UInt64.ofNat (
    b0.toNat +
    b1.toNat * 256 +
    b2.toNat * 65536 +
    b3.toNat * 16777216 +
    b4.toNat * 4294967296 +
    b5.toNat * 1099511627776 +
    b6.toNat * 281474976710656 +
    b7.toNat * 72057594037927936)

def crc32Step (crc : UInt32) (b : UInt8) : UInt32 :=
  let rec go : Nat → UInt32 → UInt32
    | 0, c => c
    | k + 1, c =>
      let c' := if (c &&& 1) == 1 then (c >>> 1) ^^^ 0xEDB88320 else c >>> 1
      go k c'
  go 8 (crc ^^^ b.toUInt32)

def crc32 (bs : List UInt8) : UInt32 :=
  (bs.foldl crc32Step 0xFFFFFFFF) ^^^ 0xFFFFFFFF

structure RawHeader where
  magic : List UInt8
  ftype : UInt8
  flags : UInt8
  reserved : UInt16
  seq : UInt32
  crc : UInt32
  payloadLen : UInt64
  deriving DecidableEq, Repr

def encodeHeader (h : RawHeader) : List UInt8 :=
  h.magic ++ [h.ftype, h.flags] ++ writeU16LE h.reserved ++
    writeU32LE h.seq ++ writeU32LE h.crc ++ writeU64LE h.payloadLen

def parseHeader : List UInt8 → Option RawHeader
  | [m0, m1, m2, m3, ft, fl, r0, r1, s0, s1, s2, s3, c0, c1, c2, c3,
     l0, l1, l2, l3, l4, l5, l6, l7] =>
    some {
      magic := [m0, m1, m2, m3]
      ftype := ft
      flags := fl
      reserved := readU16LE r0 r1
      seq := readU32LE s0 s1 s2 s3
      crc := readU32LE c0 c1 c2 c3
      payloadLen := readU64LE l0 l1 l2 l3 l4 l5 l6 l7
    }
  | _ => none

structure ChunkHead where
  layer : UInt32
  which : UInt8
  res0 : UInt8
  res1 : UInt16
  tokenStart : UInt32
  tokenCount : UInt32
  deriving DecidableEq, Repr

def encodeChunkHead (c : ChunkHead) : List UInt8 :=
  writeU32LE c.layer ++ [c.which, c.res0] ++ writeU16LE c.res1 ++
    writeU32LE c.tokenStart ++ writeU32LE c.tokenCount

def parseChunkHead : List UInt8 → Option ChunkHead
  | [l0, l1, l2, l3, w, r0, r1, r2, a0, a1, a2, a3, t0, t1, t2, t3] =>
    some {
      layer := readU32LE l0 l1 l2 l3
      which := w
      res0 := r0
      res1 := readU16LE r1 r2
      tokenStart := readU32LE a0 a1 a2 a3
      tokenCount := readU32LE t0 t1 t2 t3
    }
  | _ => none

structure StateHead where
  layer : UInt32
  kind : UInt32
  deriving DecidableEq, Repr

def encodeStateHead (s : StateHead) : List UInt8 :=
  writeU32LE s.layer ++ writeU32LE s.kind

def parseStateHead : List UInt8 → Option StateHead
  | [l0, l1, l2, l3, k0, k1, k2, k3] =>
    some { layer := readU32LE l0 l1 l2 l3, kind := readU32LE k0 k1 k2 k3 }
  | _ => none

inductive WireErr where
  | truncated
  | badHeader
  | badCrc
  | needDescriptor
  | duplicateDescriptor
  | unexpectedTokens
  | badTokensLen
  | badChunkHead
  | badChunkLen
  | badState
  | badStateLen
  | frameAfterEnd
  | trailingBytes
  | badTiling
  | missingState
  deriving DecidableEq, Repr

def checkHeader (cap expectedSeq : Nat) (h : RawHeader) : Except WireErr FType :=
  if h.magic != magicBytes then .error .badHeader
  else match FType.ofUInt8 h.ftype with
  | none => .error .badHeader
  | some ft =>
    let n := h.payloadLen.toNat
    let tooShort := (ft == .chunk && n < chunkHeadSize) || (ft == .state && n < stateHeadSize)
    if h.flags != 0 || h.reserved != 0 || h.seq.toNat != expectedSeq ||
       n > cap || tooShort || (ft == .endFrame && n != 0) then
      .error .badHeader
    else
      .ok ft

def lookupStateBytes (specs : List (Nat × Nat)) (kind : Nat) : Option Nat :=
  match specs.find? (fun p => p.1 == kind) with
  | some (_, bytes) => some bytes
  | none => none

def spanLe (x y : Chunks.Span) : Bool :=
  x.1 < y.1 || (x.1 == y.1 && x.2 ≤ y.2)

def insertSpan (s : Chunks.Span) : List Chunks.Span → List Chunks.Span
  | [] => [s]
  | x :: xs => if spanLe s x then s :: x :: xs else x :: insertSpan s xs

def sortSpans : List Chunks.Span → List Chunks.Span
  | [] => []
  | x :: xs => insertSpan x (sortSpans xs)

def spansFor (layer which : Nat) (all : List (Nat × Nat × Nat × Nat)) : List Chunks.Span :=
  all.filterMap (fun (l, w, a, t) => if l == layer && w == which then some (a, t) else none)

def allPlanesTile (cfg : StreamConfig) (all : List (Nat × Nat × Nat × Nat)) : Bool :=
  (List.range cfg.nLayer).all (fun layer =>
    Chunks.tiles cfg.nTokens cfg.wireStart (sortSpans (spansFor layer 0 all)) &&
    Chunks.tiles cfg.nTokens cfg.wireStart (sortSpans (spansFor layer 1 all)))

def allStatesPresent (cfg : StreamConfig) (seen : List (Nat × Nat)) : Bool :=
  cfg.stateLayers.all (fun layer =>
    cfg.stateSpecs.all (fun (k, _) => seen.contains (layer, k)))

structure RecState where
  seq : Nat
  haveDesc : Bool
  sawTokens : Bool
  sawBody : Bool
  done : Bool
  chunkSpans : List (Nat × Nat × Nat × Nat)
  seenStates : List (Nat × Nat)
  frames : List (FType × Nat)
  deriving DecidableEq, Repr

def RecState.init : RecState :=
  { seq := 0
    haveDesc := false
    sawTokens := false
    sawBody := false
    done := false
    chunkSpans := []
    seenStates := []
    frames := [] }

def stepFrame (cfg : StreamConfig) (st : RecState) (hdr : RawHeader) (payload : List UInt8) :
    Except WireErr RecState :=
  if st.done then .error .frameAfterEnd
  else
    let cap := if st.haveDesc then cfg.maxPayload else maxDescriptorBytes
    match checkHeader cap st.seq hdr with
    | .error e => .error e
    | .ok ft =>
      if payload.length != hdr.payloadLen.toNat then .error .truncated
      else if crc32 payload != hdr.crc then .error .badCrc
      else match st.haveDesc, ft with
      | false, .descriptor =>
        .ok { st with
          seq := st.seq + 1
          haveDesc := true
          frames := st.frames ++ [(.descriptor, st.seq)] }
      | false, _ => .error .needDescriptor
      | true, .descriptor => .error .duplicateDescriptor
      | true, .tokens =>
        if st.sawTokens || st.sawBody then .error .unexpectedTokens
        else if payload.length % 4 != 0 then .error .badTokensLen
        else if !(payload.length / 4 == 0 || payload.length / 4 == cfg.nTokens) then
          .error .badTokensLen
        else
          .ok { st with
            seq := st.seq + 1
            sawTokens := true
            frames := st.frames ++ [(.tokens, st.seq)] }
      | true, .chunk =>
        match parseChunkHead (payload.take chunkHeadSize) with
        | none => .error .badChunkHead
        | some ch =>
          if ch.res0 != 0 || ch.res1 != 0 ||
             ch.layer.toNat ≥ cfg.nLayer || ch.which.toNat ≥ 2 ||
             ch.tokenCount.toNat == 0 ||
             ch.tokenStart.toNat + ch.tokenCount.toNat > cfg.nTokens then
            .error .badChunkHead
          else
            let fmt := cfg.layerFormat ch.which.toNat ch.layer.toNat
            let d := cfg.dimFor ch.which.toNat
            let need := chunkHeadSize + payloadBytes fmt cfg.nHeadKv ch.tokenCount.toNat d
            if payload.length != need then .error .badChunkLen
            else
              .ok { st with
                seq := st.seq + 1
                sawBody := true
                chunkSpans := (ch.layer.toNat, ch.which.toNat, ch.tokenStart.toNat, ch.tokenCount.toNat) :: st.chunkSpans
                frames := st.frames ++ [(.chunk, st.seq)] }
      | true, .state =>
        match parseStateHead (payload.take stateHeadSize) with
        | none => .error .badState
        | some sh =>
          let layer := sh.layer.toNat
          let kind := sh.kind.toNat
          if !cfg.stateLayers.contains layer then .error .badState
          else match lookupStateBytes cfg.stateSpecs kind with
          | none => .error .badState
          | some bytes =>
            if st.seenStates.contains (layer, kind) then .error .badState
            else if payload.length != stateHeadSize + bytes then .error .badStateLen
            else
              .ok { st with
                seq := st.seq + 1
                sawBody := true
                seenStates := (layer, kind) :: st.seenStates
                frames := st.frames ++ [(.state, st.seq)] }
      | true, .endFrame =>
        .ok { st with
          seq := st.seq + 1
          done := true
          frames := st.frames ++ [(.endFrame, st.seq)] }

def recognizeLoop (cfg : StreamConfig) : Nat → RecState → List UInt8 → Except WireErr RecState
  | 0, st, bs =>
    if st.done then
      if bs.isEmpty then .ok st else .error .trailingBytes
    else
      .error .truncated
  | fuel + 1, st, bs =>
    if st.done then
      if bs.isEmpty then .ok st else .error .trailingBytes
    else if bs.length < frameHeaderSize then
      .error .truncated
    else
      match parseHeader (bs.take frameHeaderSize) with
      | none => .error .truncated
      | some hdr =>
        let cap := if st.haveDesc then cfg.maxPayload else maxDescriptorBytes
        match checkHeader cap st.seq hdr with
        | .error e => .error e
        | .ok _ =>
          let n := hdr.payloadLen.toNat
          let rest := bs.drop frameHeaderSize
          if rest.length < n then
            .error .truncated
          else
            let payload := rest.take n
            let tail := rest.drop n
            match stepFrame cfg st hdr payload with
            | .error e => .error e
            | .ok st' => recognizeLoop cfg fuel st' tail

structure ValidStream where
  frames : List (FType × Nat)
  chunkSpans : List (Nat × Nat × Nat × Nat)
  seenStates : List (Nat × Nat)
  bytesConsumed : Nat
  deriving DecidableEq, Repr

def recognize (cfg : StreamConfig) (raw : List UInt8) : Except WireErr ValidStream :=
  match recognizeLoop cfg (raw.length + 1) RecState.init raw with
  | .error e => .error e
  | .ok st =>
    if !st.haveDesc || !st.done then .error .truncated
    else if !allPlanesTile cfg st.chunkSpans then .error .badTiling
    else if !allStatesPresent cfg st.seenStates then .error .missingState
    else .ok {
      frames := st.frames
      chunkSpans := st.chunkSpans
      seenStates := st.seenStates
      bytesConsumed := raw.length
    }

/-- Regular outer frame sequence predicate: DESC · TOKENS? · (CHUNK | STATE)* · END
    with strictly monotonic sequence numbers 0, 1, ..., k-1. -/
def ValidBodyFrames : Bool → Bool → Nat → List (FType × Nat) → Prop
  | _, _, s, [(.endFrame, s')] => s' = s
  | sawTok, sawBody, s, (ft, s') :: rest =>
    s' = s ∧
    match ft with
    | .tokens => sawTok = false ∧ sawBody = false ∧ ValidBodyFrames true false (s + 1) rest
    | .chunk => ValidBodyFrames sawTok true (s + 1) rest
    | .state => ValidBodyFrames sawTok true (s + 1) rest
    | _ => False
  | _, _, _, [] => False

def ValidFrameSeq : List (FType × Nat) → Prop
  | (.descriptor, 0) :: rest => ValidBodyFrames false false 1 rest
  | _ => False

/-- Wire frame representation for round-trip completeness. -/
structure WireFrame where
  ftype : FType
  payload : List UInt8
  deriving DecidableEq, Repr

def encodeWireFrame (seq : Nat) (wf : WireFrame) : List UInt8 :=
  let hdr : RawHeader := {
    magic := magicBytes
    ftype := wf.ftype.toUInt8
    flags := 0
    reserved := 0
    seq := UInt32.ofNat seq
    crc := crc32 wf.payload
    payloadLen := UInt64.ofNat wf.payload.length
  }
  encodeHeader hdr ++ wf.payload

def encodeStreamFrom (seq : Nat) : List WireFrame → List UInt8
  | [] => []
  | wf :: rest => encodeWireFrame seq wf ++ encodeStreamFrom (seq + 1) rest

def encodeStream (frames : List WireFrame) : List UInt8 :=
  encodeStreamFrom 0 frames

/-- Specification of a well-formed XKV1 frame sequence ready for encoding. -/
def ValidWireFrames (cfg : StreamConfig) : RecState → List WireFrame → Prop
  | st, [] =>
    st.haveDesc = true ∧ st.done = true ∧
    allPlanesTile cfg st.chunkSpans = true ∧ allStatesPresent cfg st.seenStates = true
  | st, wf :: rest =>
    st.seq < 4294967296 ∧
    wf.payload.length < 18446744073709551616 ∧
    let hdr : RawHeader := {
      magic := magicBytes
      ftype := wf.ftype.toUInt8
      flags := 0
      reserved := 0
      seq := UInt32.ofNat st.seq
      crc := crc32 wf.payload
      payloadLen := UInt64.ofNat wf.payload.length
    }
    ∃ st', stepFrame cfg st hdr wf.payload = .ok st' ∧ ValidWireFrames cfg st' rest

def WellFormedStream (cfg : StreamConfig) (frames : List WireFrame) : Prop :=
  ValidWireFrames cfg RecState.init frames

-- =========================================================================
-- Frozen Claims (audited by TwinAudit.lean + verify.py + leanchecker)
-- =========================================================================

def Claims.header_roundtrip (h : RawHeader) (hm : h.magic.length = 4) : Prop :=
  parseHeader (encodeHeader h) = some h

def Claims.chunk_head_roundtrip (c : ChunkHead) : Prop :=
  parseChunkHead (encodeChunkHead c) = some c

def Claims.header_check_sound {cap expectedSeq : Nat} {h : RawHeader} {ft : FType}
    (ok : checkHeader cap expectedSeq h = .ok ft) : Prop :=
  h.magic = magicBytes ∧
  FType.ofUInt8 h.ftype = some ft ∧
  h.flags = 0 ∧
  h.reserved = 0 ∧
  h.seq.toNat = expectedSeq ∧
  h.payloadLen.toNat ≤ cap ∧
  (ft = .chunk → h.payloadLen.toNat ≥ chunkHeadSize) ∧
  (ft = .state → h.payloadLen.toNat ≥ stateHeadSize) ∧
  (ft = .endFrame → h.payloadLen.toNat = 0)

def Claims.header_check_rejects_bad (cap expectedSeq : Nat) (h : RawHeader)
    (bad : h.magic ≠ magicBytes ∨ FType.ofUInt8 h.ftype = none ∨ h.flags ≠ 0 ∨
           h.reserved ≠ 0 ∨ h.seq.toNat ≠ expectedSeq ∨ h.payloadLen.toNat > cap ∨
           (FType.ofUInt8 h.ftype = some .chunk ∧ h.payloadLen.toNat < chunkHeadSize) ∨
           (FType.ofUInt8 h.ftype = some .state ∧ h.payloadLen.toNat < stateHeadSize) ∨
           (FType.ofUInt8 h.ftype = some .endFrame ∧ h.payloadLen.toNat ≠ 0)) : Prop :=
  ∃ e, checkHeader cap expectedSeq h = .error e

def Claims.step_enforces_automaton (cfg : StreamConfig) (st : RecState)
    (hdr : RawHeader) (payload : List UInt8)
    (bad : st.done = true ∨
           (st.haveDesc = false ∧ hdr.ftype ≠ FType.descriptor.toUInt8) ∨
           (st.haveDesc = true ∧ hdr.ftype = FType.descriptor.toUInt8) ∨
           (st.haveDesc = true ∧ hdr.ftype = FType.tokens.toUInt8 ∧
            (st.sawTokens = true ∨ st.sawBody = true))) : Prop :=
  ∃ e, stepFrame cfg st hdr payload = .error e

def Claims.step_chunk_bounds {cfg : StreamConfig} {st st' : RecState}
    {hdr : RawHeader} {payload : List UInt8}
    (hft : hdr.ftype = FType.chunk.toUInt8)
    (ok : stepFrame cfg st hdr payload = .ok st') : Prop :=
  ∃ ch,
    parseChunkHead (payload.take chunkHeadSize) = some ch ∧
    ch.res0 = 0 ∧ ch.res1 = 0 ∧
    ch.layer.toNat < cfg.nLayer ∧ ch.which.toNat < 2 ∧
    ch.tokenCount.toNat > 0 ∧
    ch.tokenStart.toNat + ch.tokenCount.toNat ≤ cfg.nTokens ∧
    payload.length = chunkHeadSize +
      payloadBytes (cfg.layerFormat ch.which.toNat ch.layer.toNat)
        cfg.nHeadKv ch.tokenCount.toNat (cfg.dimFor ch.which.toNat)

def Claims.recognize_sound {cfg : StreamConfig} {raw : List UInt8} {vs : ValidStream}
    (ok : recognize cfg raw = .ok vs) : Prop :=
  vs.bytesConsumed = raw.length ∧
  ValidFrameSeq vs.frames ∧
  allPlanesTile cfg vs.chunkSpans = true ∧
  allStatesPresent cfg vs.seenStates = true

def Claims.recognize_implies_exact_plane {cfg : StreamConfig} {raw : List UInt8}
    {vs : ValidStream} {src cached : List UInt8} {stride layer which : Nat}
    (ok : recognize cfg raw = .ok vs)
    (hLayer : layer < cfg.nLayer) (hWhich : which < 2)
    (size : src.length = cfg.nTokens * stride)
    (hit : cached = src.take (cfg.wireStart * stride)) : Prop :=
  cached ++ Chunks.unpack src stride (sortSpans (spansFor layer which vs.chunkSpans)) = src

def Claims.zero_trailer_rejected {cfg : StreamConfig} {raw extra : List UInt8} {vs : ValidStream}
    (ok : recognize cfg raw = .ok vs) (hne : extra ≠ []) : Prop :=
  ∃ e, recognize cfg (raw ++ extra) = .error e

def Claims.recognize_complete {cfg : StreamConfig} {frames : List WireFrame}
    (wf : WellFormedStream cfg frames) : Prop :=
  ∃ vs, recognize cfg (encodeStream frames) = .ok vs

end NeuralSplice.XkvWire
