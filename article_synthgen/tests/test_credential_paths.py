from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import generate
import generate_articles
import generate_batches


class CredentialPathsTest(unittest.TestCase):
    def test_clients_use_the_birget_account_files_from_any_checkout(self):
        data = Path('/data/students/wiwal2741')
        mwdf = data / 'experiments/mwdf/.env'
        self.assertEqual(generate_articles.KEY_FILE, data / '.secrets/lwsynthgen_anthropic.env')
        self.assertEqual(generate_batches.KEY_FILES, {
            'mwdf': mwdf,
            'lwsynthgen': data / '.secrets/lwsynthgen_openrouter.env',
        })
        with (
            patch.dict('os.environ', clear=True),
            patch.object(Path, 'is_file', return_value=True),
            patch.object(generate, 'read_key_file') as read,
        ):
            generate.read_key()
            read.assert_called_once_with(mwdf)
