"""Example 03: Overcoming Local-Masking Myopia via Grammar-Aligned Twisted SMC."""

from __future__ import annotations

from cdecode import (
    ByteBPETokenizer,
    DecodeConfig,
    DecodeMode,
    GrammarCreditTable,
    SamplingParams,
    StandardConstrainedDecoder,
    TabularOracleLM,
    TwistedSMCDecoder,
    compile_enum_literals_dfa,
)


def main() -> None:
    tok = ByteBPETokenizer()
    A, B, ONE, TWO, X = ord("A"), ord("B"), ord("1"), ord("2"), ord("X")

    # Under raw model P_theta:
    #   "A1" has probability 0.65 * 0.01 = 0.0065
    #   "B2" has probability 0.35 * 0.95 = 0.3325
    # True conditional posterior given output in {"A1", "B2"} puts 98.08% mass on "B2"!
    oracle = TabularOracleLM(
        tok.vocab_size,
        {
            (): {A: 0.65, B: 0.35},
            (A,): {ONE: 0.01, X: 0.99},
            (B,): {TWO: 0.95, X: 0.05},
        },
    )
    grammar = compile_enum_literals_dfa(["A1", "B2"])

    std_dec = StandardConstrainedDecoder(oracle, tok, grammar)
    smc_dec = TwistedSMCDecoder(oracle, tok, grammar, credit_table=GrammarCreditTable())

    std_b2 = sum(
        1
        for s in range(150)
        if std_dec.decode("", config=DecodeConfig(enable_jump_forward=False, sampling=SamplingParams(seed=s))).text == "B2"
    )
    smc_b2 = sum(
        1
        for s in range(150)
        if smc_dec.decode(
            "",
            config=DecodeConfig(mode=DecodeMode.TWISTED_SMC, smc_num_particles=10, sampling=SamplingParams(seed=s + 500)),
        ).text
        == "B2"
    )

    true_b2 = (0.35 * 0.95) / (0.65 * 0.01 + 0.35 * 0.95)
    print(f"Analytical Bayes Posterior P*(B2 | valid): {true_b2:.2%}")
    print(f"Naive Local-Masking Empirical P(B2):       {std_b2 / 150:.2%}")
    print(f"Grammar-Aligned Twisted SMC Empirical:     {smc_b2 / 150:.2%}")
    assert abs((smc_b2 / 150) - true_b2) < 0.05


if __name__ == "__main__":
    main()
