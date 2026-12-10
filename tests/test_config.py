import config


def test_schema_helper_keeps_decimal_precision():
    assert config._schema("a:string,p:decimal(10,2),b:int") == {"a": "string", "p": "decimal(10,2)", "b": "int"}


def test_money_columns_declared_as_decimal_10_2():
    s = config.EXPECTED_SCHEMAS["silver"]
    assert s["order_items"]["price"] == "decimal(10,2)"
    assert s["order_items"]["freight_value"] == "decimal(10,2)"
    assert s["order_payments"]["payment_value"] == "decimal(10,2)"


def test_every_configured_key_column_is_in_the_expected_schema():
    """A typo in TABLE_KEYS would silently make a check meaningless."""
    for layer, tables in config.TABLE_KEYS.items():
        for table, spec in tables.items():
            cols = config.EXPECTED_SCHEMAS[layer][table]
            for c in spec["pk"] + spec.get("required", []):
                assert c in cols, f"{layer}.{table}: key column {c} not in expected schema"


def test_every_raw_table_has_a_bronze_schema():
    assert set(config.RAW_FILES) == set(config.EXPECTED_SCHEMAS["bronze"])


def test_referential_rules_reference_known_silver_columns():
    silver = config.EXPECTED_SCHEMAS["silver"]
    for child, ccol, parent, pcol in config.REFERENTIAL_RULES:
        assert ccol in silver[child] and pcol in silver[parent]
