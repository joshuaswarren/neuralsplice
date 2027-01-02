import NeuralSplice.Specs.Boundary

/- The first target mismatch supplies the next anchor. The retry's target
   rows are supplied by a fresh causal evaluation on that corrected prefix;
   this model reasons about commits, not floating-point kernel parity. -/
namespace NeuralSplice.Repair

open Boundary

def Claims.repair_serial {State : Type} (step : State → Nat → State) (init : State)
    (prior draft first fresh : List Nat) (anchor : Nat) (fit : draft.length ≤ 7)
    (room : matchLen draft first < first.length)
    (freshRoom : matchLen ((draft.drop (matchLen draft first + 1)).take 7) fresh < fresh.length) : Prop :=
  let m := matchLen draft first
  let correction := getElem first m room
  let suffix := (draft.drop (m + 1)).take 7
  let n := matchLen suffix fresh
  let kept := (Ring.commit (Ring.submit prior (anchor :: draft)) (draft.length - m) false).map Ring.logical
  kept.bind (fun keptRows =>
    (Ring.commit (Ring.submit keptRows (correction :: suffix)) (suffix.length - n) false).map
      (fun r => step ((Ring.logical r).foldl step init) (getElem fresh n freshRoom))) =
    some (((prior ++ anchor :: first.take m) ++ correction :: fresh.take (n + 1)).foldl step init)

end NeuralSplice.Repair
