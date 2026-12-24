"""Public archive intake must stay bounded and reject corrupt or mismatched bytes."""
import sys
import unittest
import zlib
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from intake_public_cctv import exact_range, decode_member


class Response:
    def __init__(self,status=206,content_range='bytes 2-5/10',blocks=(b'abcd',)):
        self.status_code=status;self.headers={'Content-Range':content_range};self.blocks=blocks;self.read=False;self.closed=False
    def iter_content(self,_):self.read=True;yield from self.blocks
    def close(self):self.closed=True


class Session:
    def __init__(self,response):self.response=response
    def get(self,*args,**kwargs):return self.response


class PublicRangeTests(unittest.TestCase):
    def test_verified_range_returns_exact_bytes_and_closes_response(self):
        response=Response()
        self.assertEqual(exact_range('https://public.example/file.zip',2,5,10,Session(response)),b'abcd')
        self.assertTrue(response.closed)

    def test_full_archive_response_is_rejected_before_reading_body(self):
        response=Response(status=200)
        with self.assertRaises(ValueError):exact_range('https://public.example/file.zip',2,5,10,Session(response))
        self.assertFalse(response.read);self.assertTrue(response.closed)

    def test_cached_different_range_is_rejected(self):
        response=Response(content_range='bytes 6-9/10')
        with self.assertRaises(ValueError):exact_range('https://public.example/file.zip',2,5,10,Session(response))
        self.assertFalse(response.read)

    def test_truncated_and_oversized_responses_are_rejected(self):
        for blocks in [(b'ab',),(b'abcd',b'ef')]:
            response=Response(blocks=blocks)
            with self.subTest(blocks=blocks),self.assertRaises(ValueError):exact_range('https://public.example/file.zip',2,5,10,Session(response))

    def test_unsafe_or_oversized_ranges_never_start_a_request(self):
        for url,start,end,total in [('http://example.org/a',0,1,10),('https://example.org/a',-1,1,10),('https://example.org/a',0,10,10),('https://example.org/a',0,70_000_000,80_000_000)]:
            with self.subTest(url=url,start=start,end=end),self.assertRaises(ValueError):exact_range(url,start,end,total,session=None)


class ArchiveIntegrityTests(unittest.TestCase):
    def compressed(self,data):
        encoder=zlib.compressobj(wbits=-15);return encoder.compress(data)+encoder.flush()

    def test_valid_member_is_decoded_without_executing_archive_contents(self):
        data=b'Original recorded-video bytes'
        self.assertEqual(decode_member(self.compressed(data),8,len(data),zlib.crc32(data)&0xffffffff),data)

    def test_crc_mismatch_is_rejected(self):
        data=b'video bytes'
        with self.assertRaises(ValueError):decode_member(self.compressed(data),8,len(data),0)

    def test_decompression_stops_at_declared_member_size(self):
        data=b'x'*2000
        with self.assertRaises(ValueError):decode_member(self.compressed(data),8,10,zlib.crc32(data)&0xffffffff)

    def test_trailing_compressed_payload_and_unsupported_types_are_rejected(self):
        data=b'video'
        with self.assertRaises(ValueError):decode_member(self.compressed(data)+b'extra',8,len(data),zlib.crc32(data)&0xffffffff)
        with self.assertRaises(ValueError):decode_member(data,99,len(data),zlib.crc32(data)&0xffffffff)


if __name__=='__main__':unittest.main()
