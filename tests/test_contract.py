# Copyright (c) 2026 Ashutosh Sinha. All rights reserved. Sūci ML. Proprietary: see LICENSE.
import re
from pathlib import Path

import suci_ml

PROTO = Path(__file__).resolve().parents[1] / "proto/suci/ml/v1/ml.proto"


def test_every_service_is_in_the_contract():
    text = PROTO.read_text()
    assert sorted(re.findall(r"^service (\w+)", text, re.M)) == sorted(suci_ml.SERVICES)


def test_the_contract_targets_the_java_server():
    assert 'option java_package = "com.ash.suci.ml.v1";' in PROTO.read_text()
