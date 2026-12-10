import hashlib,json,tempfile,unittest,zipfile
from pathlib import Path
from ..artifacts import export_bundle,verify_bundle,install,digest
class BundleTests(unittest.TestCase):
    def test_roundtrip_corruption_and_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/"source/pilot";source.mkdir(parents=True)
            (source/"sample.json").write_text('{"value": 3}')
            archive=root/"bundle.zip";export_bundle(root/"source",archive)
            checksum=digest(archive.read_bytes());dest=root/"installed"
            install(archive,dest,checksum)
            self.assertEqual((dest/"pilot/sample.json").read_bytes(),(source/"sample.json").read_bytes())
            with self.assertRaises(ValueError):install(archive,dest,checksum)
            with self.assertRaises(ValueError):verify_bundle(archive,"0"*64)
    def test_traversal_rejected_before_install(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);archive=root/"evil.zip";data=b"bad"
            name="pilot/../../escape.json"
            with zipfile.ZipFile(archive,"w") as z:
                z.writestr(name,data)
                z.writestr("BUNDLE.json",json.dumps(dict(schema="diagnostic-bundle-v1",
                    files={name:dict(size=3,sha256=digest(data))})))
            dest=root/"dest"
            with self.assertRaises(ValueError):install(archive,dest,digest(archive.read_bytes()))
            self.assertFalse(dest.exists())
    def test_member_hash_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive=Path(tmp)/"bad.zip"
            with zipfile.ZipFile(archive,"w") as z:
                z.writestr("pilot/a.json",b"new")
                z.writestr("BUNDLE.json",json.dumps(dict(schema="diagnostic-bundle-v1",
                    files={"pilot/a.json":dict(size=3,sha256=digest(b"old"))})))
            with self.assertRaises(ValueError):verify_bundle(archive,digest(archive.read_bytes()))
