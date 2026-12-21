import NeuralSplice.Specs.XkvWire

namespace NeuralSplice.XkvWire

private theorem loop_append_extra_fails {cfg : StreamConfig} :
    ∀ fuel1 fuel2 st bs extra stEnd,
      recognizeLoop cfg fuel1 st bs = .ok stEnd →
      extra ≠ [] →
      ∀ st2, recognizeLoop cfg fuel2 st (bs ++ extra) ≠ .ok st2
  | 0, fuel2, st, bs, extra, stEnd, hok, hne, st2 => by
    unfold recognizeLoop at hok
    split at hok
    · rename_i hdone
      split at hok
      · rename_i hemp
        have hbs : bs = [] := List.isEmpty_iff.mp hemp
        subst hbs
        have hne' : extra.isEmpty = false := by
          cases extra with
          | nil => exact False.elim (hne rfl)
          | cons _ _ => rfl
        cases fuel2 with
        | zero => simp [recognizeLoop, hdone, hne']
        | succ f => simp [recognizeLoop, hdone, hne']
      · cases hok
    · cases hok
  | fuel1 + 1, fuel2, st, bs, extra, stEnd, hok, hne, st2 => by
    unfold recognizeLoop at hok
    split at hok
    · rename_i hdone
      split at hok
      · rename_i hemp
        have hbs : bs = [] := List.isEmpty_iff.mp hemp
        subst hbs
        have hne' : extra.isEmpty = false := by
          cases extra with
          | nil => exact False.elim (hne rfl)
          | cons _ _ => rfl
        cases fuel2 with
        | zero => simp [recognizeLoop, hdone, hne']
        | succ f => simp [recognizeLoop, hdone, hne']
      · cases hok
    · rename_i hnotdone
      have hdone : st.done = false := by cases hd : st.done <;> simp_all
      split at hok
      · cases hok
      · rename_i hlen
        have hge : frameHeaderSize ≤ bs.length := Nat.le_of_not_lt hlen
        cases hph : parseHeader (bs.take frameHeaderSize) with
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
            · rename_i hrest
              have hrge : hdr.payloadLen.toNat ≤ (bs.drop frameHeaderSize).length :=
                Nat.le_of_not_lt hrest
              cases hstep : stepFrame cfg st hdr ((bs.drop frameHeaderSize).take hdr.payloadLen.toNat) with
              | error e => rw [hstep] at hok; cases hok
              | ok st' =>
                rw [hstep] at hok
                dsimp only at hok
                cases fuel2 with
                | zero => simp [recognizeLoop, hdone]
                | succ fuel2' =>
                  unfold recognizeLoop
                  have hlen2 : ¬ (bs ++ extra).length < frameHeaderSize := by
                    rw [List.length_append]; omega
                  have htake1 : (bs ++ extra).take frameHeaderSize = bs.take frameHeaderSize :=
                    List.take_append_of_le_length hge
                  have hdrop1 : (bs ++ extra).drop frameHeaderSize = bs.drop frameHeaderSize ++ extra :=
                    List.drop_append_of_le_length hge
                  have hlen3 : ¬ (bs.drop frameHeaderSize ++ extra).length < hdr.payloadLen.toNat := by
                    rw [List.length_append]; omega
                  have htake2 :
                      (bs.drop frameHeaderSize ++ extra).take hdr.payloadLen.toNat =
                      (bs.drop frameHeaderSize).take hdr.payloadLen.toNat :=
                    List.take_append_of_le_length hrge
                  have hdrop2 :
                      (bs.drop frameHeaderSize ++ extra).drop hdr.payloadLen.toNat =
                      (bs.drop frameHeaderSize).drop hdr.payloadLen.toNat ++ extra :=
                    List.drop_append_of_le_length hrge
                  simp only [hdone, Bool.false_eq_true, ↓reduceIte, hlen2, htake1, hph, hchk,
                    hdrop1, hlen3, htake2, hdrop2, hstep]
                  exact loop_append_extra_fails fuel1 fuel2' st'
                    ((bs.drop frameHeaderSize).drop hdr.payloadLen.toNat) extra stEnd hok hne st2

theorem zero_trailer_rejected {cfg : StreamConfig} {raw extra : List UInt8} {vs : ValidStream}
    (ok : recognize cfg raw = .ok vs) (hne : extra ≠ []) :
    ∃ e, recognize cfg (raw ++ extra) = .error e := by
  cases hres : recognize cfg (raw ++ extra) with
  | error e => exact ⟨e, rfl⟩
  | ok vs2 =>
    exfalso
    unfold recognize at ok hres
    cases hl1 : recognizeLoop cfg (raw.length + 1) RecState.init raw with
    | error e => rw [hl1] at ok; cases ok
    | ok st1 =>
      cases hl2 : recognizeLoop cfg ((raw ++ extra).length + 1) RecState.init (raw ++ extra) with
      | error e => rw [hl2] at hres; cases hres
      | ok st2 =>
        exact loop_append_extra_fails (raw.length + 1) ((raw ++ extra).length + 1)
          RecState.init raw extra st1 hl1 hne st2 hl2

end NeuralSplice.XkvWire
