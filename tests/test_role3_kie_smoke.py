import os
import unittest

from core.llm import create_client
from core.models import DomainModels


@unittest.skipUnless(os.getenv("RUN_KIE_SMOKE") == "1", "KIE generation may consume credits")
class KieSmokeTest(unittest.TestCase):
    def test_synthetic_solar_result(self):
        solar = DomainModels("solar")
        result = create_client("kie").generate(
            system_prompt=(
                "Extract one PCE result. Use publication_id SYNTHETIC and result_id R1. "
                "Set metric_name to PCE, raw_value to a string and raw_unit to %."
            ),
            user_prompt="The synthetic solar cell achieved a power conversion efficiency of 22.4%.",
            response_model=solar.models["Result"],
        )
        self.assertEqual((result.metric_name, result.raw_value, result.raw_unit), ("PCE", "22.4", "%"))
