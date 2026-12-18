import NeuralSplice.Specs.Rollback
import NeuralSplice.Proofs.Rollback.run_lossless

namespace NeuralSplice.Rollback

theorem run_equiv_greedy {ref : List Tok} (steps : List (List Tok × Nat))
    (hacc : Valid ref [] steps) (hlen : (run ref steps).length = ref.length) :
    run ref steps = ref :=
  (run_lossless steps [] List.nil_prefix hacc).eq_of_length hlen

end NeuralSplice.Rollback
