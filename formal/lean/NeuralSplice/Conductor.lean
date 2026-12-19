import NeuralSplice.Proofs.Rollback.run_lossless

namespace NeuralSplice.Rollback

/-- A change of proposal source, width or depth cannot affect an equal-length
output prefix when the target validates both schedules. -/
theorem schedule_independent {Tok : Type} {ref : List Tok} {a b : List (List Tok × Nat)}
    (ha : Valid ref [] a) (hb : Valid ref [] b)
    (hlen : (run ref a).length = (run ref b).length) : run ref a = run ref b := by
  have pa : run ref a <+: ref := run_lossless a [] List.nil_prefix ha
  have pb : run ref b <+: ref := run_lossless b [] List.nil_prefix hb
  exact (List.prefix_iff_eq_take.mp pa).trans
    ((congrArg (fun n => ref.take n) hlen).trans (List.prefix_iff_eq_take.mp pb).symm)

end NeuralSplice.Rollback
