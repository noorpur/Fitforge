from fitforge_full.features import mutation_features, parse_mutations, sequence_features


def test_parse_single_mutation():
    assert parse_mutations("A23V") == [("A", 23, "V")]


def test_parse_multiple_mutations():
    assert parse_mutations("A23V:D45N") == [("A", 23, "V"), ("D", 45, "N")]


def test_mutation_features_numeric():
    f = mutation_features("A23V")
    assert f["n_mutations"] == 1
    assert "mean_abs_d_mass" in f


def test_sequence_features_composition():
    f = sequence_features("ACDE")
    assert f["seq_len"] == 4
    assert abs(sum(f[k] for k in f if k.startswith("aa_frac_")) - 1.0) < 1e-6
