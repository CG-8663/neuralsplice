import NeuralSplice.Specs.XkvWire

namespace NeuralSplice.XkvWire

private def StateInv (st : RecState) : Prop :=
  if st.haveDesc = false then
    st.done = false ∧ st.sawTokens = false ∧ st.sawBody = false ∧ st.seq = 0 ∧ st.frames = []
  else if st.done = false then
    ∀ tail, ValidBodyFrames st.sawTokens st.sawBody st.seq tail → ValidFrameSeq (st.frames ++ tail)
  else
    ValidFrameSeq st.frames

private theorem stateInv_init : StateInv RecState.init := by
  simp [StateInv, RecState.init]

private theorem stateInv_step {cfg : StreamConfig} {st st' : RecState}
    {hdr : RawHeader} {payload : List UInt8}
    (hinv : StateInv st) (hok : stepFrame cfg st hdr payload = .ok st') :
    StateInv st' := by
  unfold stepFrame at hok
  split at hok
  · cases hok
  · rename_i hnotdone
    have hdone : st.done = false := by cases hd : st.done <;> simp_all
    dsimp only at hok
    cases hchk : checkHeader (if st.haveDesc then cfg.maxPayload else maxDescriptorBytes) st.seq hdr with
    | error e => rw [hchk] at hok; cases hok
    | ok ft =>
      rw [hchk] at hok
      dsimp only at hok
      split at hok
      · cases hok
      · split at hok
        · cases hok
        · cases hhd : st.haveDesc
          · rw [hhd] at hok
            cases ft with
            | descriptor =>
              injection hok with hst'
              subst hst'
              simp only [StateInv, hhd, ↓reduceIte] at hinv
              rcases hinv with ⟨_, hst0, hsb0, hseq, hfr⟩
              simp only [StateInv, Bool.true_eq_false, ↓reduceIte, hdone, hst0, hsb0, hseq, hfr,
                List.nil_append]
              intro tail htail
              simpa [ValidFrameSeq] using htail
            | tokens | chunk | endFrame | state => cases hok
          · rw [hhd] at hok
            simp only [StateInv, hhd, Bool.true_eq_false, ↓reduceIte, hdone] at hinv
            cases ft with
            | descriptor => cases hok
            | tokens =>
              dsimp only at hok
              split at hok
              · cases hok
              · rename_i htok
                split at hok
                · cases hok
                · split at hok
                  · cases hok
                  · injection hok with hst'
                    subst hst'
                    simp only [Bool.or_eq_true, not_or] at htok
                    have hst0 : st.sawTokens = false := by cases h : st.sawTokens <;> simp_all
                    have hsb0 : st.sawBody = false := by cases h : st.sawBody <;> simp_all
                    simp only [StateInv, Bool.true_eq_false, ↓reduceIte, hdone]
                    intro tail htail
                    rw [hsb0] at htail
                    rw [List.append_assoc]
                    apply hinv
                    rw [hst0, hsb0]
                    exact ⟨rfl, rfl, rfl, htail⟩
            | chunk =>
              dsimp only at hok
              cases hch : parseChunkHead (payload.take chunkHeadSize) with
              | none => rw [hch] at hok; cases hok
              | some ch =>
                rw [hch] at hok
                dsimp only at hok
                split at hok
                · cases hok
                · split at hok
                  · cases hok
                  · injection hok with hst'
                    subst hst'
                    simp only [StateInv, Bool.true_eq_false, ↓reduceIte, hdone]
                    intro tail htail
                    rw [List.append_assoc]
                    apply hinv
                    exact ⟨rfl, htail⟩
            | state =>
              dsimp only at hok
              cases hsh : parseStateHead (payload.take stateHeadSize) with
              | none => rw [hsh] at hok; cases hok
              | some sh =>
                rw [hsh] at hok
                dsimp only at hok
                split at hok
                · cases hok
                · cases hlu : lookupStateBytes cfg.stateSpecs sh.kind.toNat with
                  | none => rw [hlu] at hok; cases hok
                  | some bytes =>
                    rw [hlu] at hok
                    dsimp only at hok
                    split at hok
                    · cases hok
                    · split at hok
                      · cases hok
                      · injection hok with hst'
                        subst hst'
                        simp only [StateInv, Bool.true_eq_false, ↓reduceIte, hdone]
                        intro tail htail
                        rw [List.append_assoc]
                        apply hinv
                        exact ⟨rfl, htail⟩
            | endFrame =>
              injection hok with hst'
              subst hst'
              simp only [StateInv, Bool.true_eq_false, ↓reduceIte]
              apply hinv
              simp [ValidBodyFrames]

private theorem stateInv_loop {cfg : StreamConfig} :
    ∀ fuel st bs stEnd, StateInv st → recognizeLoop cfg fuel st bs = .ok stEnd → StateInv stEnd
  | 0, st, bs, stEnd, hinv, hok => by
    unfold recognizeLoop at hok
    split at hok
    · split at hok
      · injection hok with h; subst h; exact hinv
      · cases hok
    · cases hok
  | fuel + 1, st, bs, stEnd, hinv, hok => by
    unfold recognizeLoop at hok
    split at hok
    · split at hok
      · injection hok with h; subst h; exact hinv
      · cases hok
    · split at hok
      · cases hok
      · cases hph : parseHeader (bs.take frameHeaderSize) with
        | none => rw [hph] at hok; cases hok
        | some hdr =>
          rw [hph] at hok
          dsimp only at hok
          cases hchk : checkHeader (if st.haveDesc then cfg.maxPayload else maxDescriptorBytes) st.seq hdr with
          | error e => rw [hchk] at hok; cases hok
          | ok ft =>
            rw [hchk] at hok
            dsimp only at hok
            split at hok
            · cases hok
            · cases hstep : stepFrame cfg st hdr ((bs.drop frameHeaderSize).take hdr.payloadLen.toNat) with
              | error e => rw [hstep] at hok; cases hok
              | ok st' =>
                rw [hstep] at hok
                dsimp only at hok
                exact stateInv_loop fuel st' _ stEnd (stateInv_step hinv hstep) hok

theorem recognize_sound {cfg : StreamConfig} {raw : List UInt8} {vs : ValidStream}
    (ok : recognize cfg raw = .ok vs) :
    vs.bytesConsumed = raw.length ∧
    ValidFrameSeq vs.frames ∧
    allPlanesTile cfg vs.chunkSpans = true ∧
    allStatesPresent cfg vs.seenStates = true := by
  unfold recognize at ok
  split at ok
  · cases ok
  · rename_i st hloop
    have hinv := stateInv_loop (raw.length + 1) RecState.init raw st stateInv_init hloop
    split at ok
    · cases ok
    · rename_i hhd
      split at ok
      · cases ok
      · rename_i htile
        split at ok
        · cases ok
        · rename_i hst
          injection ok with hvs
          subst hvs
          simp only [Bool.or_eq_true, Bool.not_eq_true', not_or] at hhd
          have hdesc : st.haveDesc = true := by cases h : st.haveDesc <;> simp_all
          have hdone : st.done = true := by cases h : st.done <;> simp_all
          have ht : allPlanesTile cfg st.chunkSpans = true := by
            cases h : allPlanesTile cfg st.chunkSpans <;> simp_all
          have hs : allStatesPresent cfg st.seenStates = true := by
            cases h : allStatesPresent cfg st.seenStates <;> simp_all
          simp only [StateInv, hdesc, hdone, Bool.true_eq_false, ↓reduceIte] at hinv
          exact ⟨rfl, hinv, ht, hs⟩

end NeuralSplice.XkvWire
