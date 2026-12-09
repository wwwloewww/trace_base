import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import modern_collect_bfcl as transfer


class ArchiveReadbackTests(unittest.TestCase):
    def test_transient_bad_readback_retries_identical_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'archive.bin';payload=b'verified scientific archive';path.write_bytes(payload)
            uploads=[];reads=[]
            def open_url(request,**kwargs):
                if isinstance(request,str):
                    reads.append(True);data=b'corrupt' if len(reads)==1 else payload
                else:uploads.append(request.data.read());data=b''
                response=io.BytesIO(data);response.status=200;return response
            with patch.object(transfer.urllib.request,'urlopen',side_effect=open_url),patch.object(transfer.time,'sleep'):
                result=transfer.verified_archive_upload(path,{'put':'https://archive.invalid/put','get':'https://archive.invalid/get','object':'synthetic'})
            self.assertEqual(uploads,[payload,payload]);self.assertEqual(result['transfer_attempts'],2)
            self.assertTrue(result['full_oss_readback_verified']);self.assertEqual(result['bytes'],len(payload))

    def test_persistent_bad_readback_is_never_marked_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'archive.bin';path.write_bytes(b'correct archive');uploads=[]
            def open_url(request,**kwargs):
                if not isinstance(request,str):uploads.append(request.data.read())
                response=io.BytesIO(b'incorrect');response.status=200;return response
            with patch.object(transfer.urllib.request,'urlopen',side_effect=open_url),patch.object(transfer.time,'sleep'):
                with self.assertRaises(OSError):transfer.verified_archive_upload(path,{'put':'https://archive.invalid/put','get':'https://archive.invalid/get','object':'synthetic'})
            self.assertEqual(len(uploads),3);self.assertTrue(all(p==b'correct archive' for p in uploads))
