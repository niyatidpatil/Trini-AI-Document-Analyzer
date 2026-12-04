import unittest

from core.rag import display_model_name


class DisplayModelNameTests(unittest.TestCase):
    def test_formats(self):
        self.assertEqual(display_model_name("gemini-3.8-flash"), "Gemini 3.8 Flash")
        self.assertEqual(display_model_name("gemini-3.5-flash-lite"), "Gemini 3.5 Flash Lite")

    def test_empty(self):
        self.assertEqual(display_model_name(""), "Gemini")


if __name__ == "__main__":
    unittest.main()
