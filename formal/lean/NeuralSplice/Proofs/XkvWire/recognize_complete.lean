import NeuralSplice.Specs.XkvWire
import NeuralSplice.Proofs.XkvWire.header_roundtrip

namespace NeuralSplice.XkvWire

private theorem encodeHeader_length (h : RawHeader) (hm : h.magic.length = 4) :
    (encodeHeader h).length = frameHeaderSize := by
  simp [encodeHeader, writeU16LE, writeU32LE, writeU64LE, hm, frameHeaderSize]

private theorem step_ok_props {cfg : StreamConfig} {st st' : RecState}
    {hdr : RawHeader} {payload : List UInt8}
    (h : stepFrame cfg st hdr payload = .ok st') :
    st.done = false ∧
    (∃ ft, checkHeader (if st.haveDesc then cfg.maxPayload else maxDescriptorBytes) st.seq hdr = .ok ft) ∧
    st'.seq = st.seq + 1 := by
  unfold stepFrame at h
  split at h
  · cases h
  · rename_i hnotdone
    have hdone : st.done = false := by cases hd : st.done <;> simp_all
    dsimp only at h
    cases hchk : checkHeader (if st.haveDesc then cfg.maxPayload else maxDescriptorBytes) st.seq hdr with
    | error e => rw [hchk] at h; cases h
    | ok ft =>
      rw [hchk] at h
      dsimp only at h
      split at h
      · cases h
      · split at h
        · cases h
        · refine ⟨hdone, ⟨ft, rfl⟩, ?_⟩
          cases hhd : st.haveDesc
          · rw [hhd] at h
            cases ft with
            | descriptor => injection h with heq; subst heq; rfl
            | tokens | chunk | endFrame | state => cases h
          · rw [hhd] at h
            cases ft with
            | descriptor => cases h
            | tokens =>
              dsimp only at h
              split at h
              · cases h
              · split at h
                · cases h
                · split at h
                  · cases h
                  · injection h with heq; subst heq; rfl
            | chunk =>
              dsimp only at h
              cases hch : parseChunkHead (payload.take chunkHeadSize) with
              | none => rw [hch] at h; cases h
              | some ch =>
                rw [hch] at h
                dsimp only at h
                split at h
                · cases h
                · split at h
                  · cases h
                  · injection h with heq; subst heq; rfl
            | state =>
              dsimp only at h
              cases hsh : parseStateHead (payload.take stateHeadSize) with
              | none => rw [hsh] at h; cases h
              | some sh =>
                rw [hsh] at h
                dsimp only at h
                split at h
                · cases h
                · cases hlu : lookupStateBytes cfg.stateSpecs sh.kind.toNat with
                  | none => rw [hlu] at h; cases h
                  | some bytes =>
                    rw [hlu] at h
                    dsimp only at h
                    split at h
                    · cases h
                    · split at h
                      · cases h
                      · injection h with heq; subst heq; rfl
            | endFrame =>
              injection h with heq; subst heq; rfl

private theorem recognizeLoop_complete {cfg : StreamConfig} :
    ∀ frames st fuel,
      ValidWireFrames cfg st frames →
      (encodeStreamFrom st.seq frames).length + 1 ≤ fuel →
      ∃ stEnd,
        recognizeLoop cfg fuel st (encodeStreamFrom st.seq frames) = .ok stEnd ∧
        stEnd.haveDesc = true ∧ stEnd.done = true ∧
        allPlanesTile cfg stEnd.chunkSpans = true ∧
        allStatesPresent cfg stEnd.seenStates = true
  | [], st, fuel, hwf, _ => by
    rcases hwf with ⟨hhd, hdone, htile, hst⟩
    refine ⟨st, ?_, hhd, hdone, htile, hst⟩
    cases fuel with
    | zero => simp [encodeStreamFrom, recognizeLoop, hdone]
    | succ f => simp [encodeStreamFrom, recognizeLoop, hdone]
  | wf :: rest, st, fuel, hwf, hfuel => by
    rcases hwf with ⟨hseqLt, hlenLt, st', hstep, hrest⟩
    let hdr : RawHeader := {
      magic := magicBytes
      ftype := wf.ftype.toUInt8
      flags := 0
      reserved := 0
      seq := UInt32.ofNat st.seq
      crc := crc32 wf.payload
      payloadLen := UInt64.ofNat wf.payload.length
    }
    have ⟨hdone, ⟨ft, hchk⟩, hseq'⟩ := step_ok_props hstep
    have hhdrLen : (encodeHeader hdr).length = frameHeaderSize :=
      encodeHeader_length hdr (by rfl)
    have hpl : hdr.payloadLen.toNat = wf.payload.length := by
      simp only [hdr]
      simpa using Nat.mod_eq_of_lt hlenLt
    have henc :
        encodeStreamFrom st.seq (wf :: rest) =
        encodeHeader hdr ++ (wf.payload ++ encodeStreamFrom st'.seq rest) := by
      simp [encodeStreamFrom, encodeWireFrame, hdr, hseq', List.append_assoc]
    have hlenTotal :
        (encodeStreamFrom st.seq (wf :: rest)).length =
        24 + wf.payload.length + (encodeStreamFrom st'.seq rest).length := by
      rw [henc, List.length_append, List.length_append, hhdrLen]
      simp [frameHeaderSize]
      omega
    cases fuel with
    | zero => omega
    | succ fuel' =>
      have hfuel' : (encodeStreamFrom st'.seq rest).length + 1 ≤ fuel' := by
        rw [hlenTotal] at hfuel
        omega
      have htakeHdr :
          (encodeHeader hdr ++ (wf.payload ++ encodeStreamFrom st'.seq rest)).take frameHeaderSize =
          encodeHeader hdr := by
        rw [List.take_append_of_le_length (by omega), ← hhdrLen, List.take_length]
      have hdropHdr :
          (encodeHeader hdr ++ (wf.payload ++ encodeStreamFrom st'.seq rest)).drop frameHeaderSize =
          wf.payload ++ encodeStreamFrom st'.seq rest := by
        rw [List.drop_append_of_le_length (by omega), ← hhdrLen, List.drop_length, List.nil_append]
      have htakePay :
          (wf.payload ++ encodeStreamFrom st'.seq rest).take wf.payload.length = wf.payload := by
        rw [List.take_append_of_le_length (Nat.le_refl _), List.take_length]
      have hdropPay :
          (wf.payload ++ encodeStreamFrom st'.seq rest).drop wf.payload.length =
          encodeStreamFrom st'.seq rest := by
        rw [List.drop_append_of_le_length (Nat.le_refl _), List.drop_length, List.nil_append]
      have hrt : parseHeader (encodeHeader hdr) = some hdr := header_roundtrip hdr (by rfl)
      have hih := recognizeLoop_complete rest st' fuel' hrest hfuel'
      rcases hih with ⟨stEnd, hloop, hhd, hdoneEnd, htile, hstEnd⟩
      refine ⟨stEnd, ?_, hhd, hdoneEnd, htile, hstEnd⟩
      rw [henc]
      unfold recognizeLoop
      have hnotLt1 : ¬ (encodeHeader hdr ++ (wf.payload ++ encodeStreamFrom st'.seq rest)).length < frameHeaderSize := by
        rw [List.length_append, hhdrLen]; omega
      have hnotLt2 : ¬ (wf.payload ++ encodeStreamFrom st'.seq rest).length < wf.payload.length := by
        rw [List.length_append]; omega
      simp only [hdone, Bool.false_eq_true, ↓reduceIte, hnotLt1, htakeHdr, hrt, hdropHdr, hpl,
        hnotLt2, htakePay, hdropPay]
      rw [hchk]
      dsimp only
      rw [hstep]
      exact hloop

theorem recognize_complete {cfg : StreamConfig} {frames : List WireFrame}
    (wf : WellFormedStream cfg frames) :
    ∃ vs, recognize cfg (encodeStream frames) = .ok vs := by
  have ⟨stEnd, hloop, hhd, hdone, htile, hst⟩ :=
    recognizeLoop_complete frames RecState.init ((encodeStream frames).length + 1) wf (Nat.le_refl _)
  refine ⟨{
    frames := stEnd.frames
    chunkSpans := stEnd.chunkSpans
    seenStates := stEnd.seenStates
    bytesConsumed := (encodeStream frames).length
  }, ?_⟩
  have hloop' :
      recognizeLoop cfg ((encodeStream frames).length + 1) RecState.init (encodeStream frames) =
      .ok stEnd := hloop
  unfold recognize
  rw [hloop']
  simp [hhd, hdone, htile, hst]

end NeuralSplice.XkvWire
