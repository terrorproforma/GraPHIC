import GraPHICFormal.ECDICorrection
open GraPHICFormal.ECDICorrection
namespace Candidate
def weights : Knots := ⟨(1024 : Rat) / 1024, (1385 : Rat) / 1024, (1024 : Rat) / 1024, (663 : Rat) / 1024, (1024 : Rat) / 1024⟩
theorem valid : Valid weights := by decide +kernel
theorem rate (M ν : Rat) (hm : 0 ≤ M) (hn : 0 ≤ ν) :
    ν * (1 / 2) ≤ correctedRate weights M ν ∧ correctedRate weights M ν ≤ ν * (3 / 2) :=
  corrected_rate_bounds weights valid M ν hm hn
#print axioms rate
end Candidate
