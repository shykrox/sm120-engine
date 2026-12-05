import json, os, pathlib, struct, subprocess, tempfile, unittest, hashlib
ROOT = pathlib.Path(__file__).resolve().parents[2]

def shard(path, tensors):
    header, data = {}, b''
    for name, (shape, bits) in tensors.items():
        raw = struct.pack('<' + 'H'*len(bits), *bits)
        header[name] = {'dtype':'BF16', 'shape':shape, 'data_offsets':[len(data),len(data)+len(raw)]}
        data += raw
    h = json.dumps(header, separators=(',',':')).encode()
    path.write_bytes(struct.pack('<Q', len(h)) + h + data)

class CompilerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.p = pathlib.Path(self.tmp.name)
        (self.p/'config.json').write_text('{"model_type":"qwen3","hidden_size":2}')
        shard(self.p/'one.safetensors', {'weight':([2], [0x3f80, 0xc000])})
    def tearDown(self): self.tmp.cleanup()
    def run_compiler(self):
        return subprocess.run(['python3', str(ROOT/'engine/compiler/compile.py'), str(self.p), '--output', str(self.p/'manifest.json')], capture_output=True, text=True)
    def test_manifest_references_shard_and_hash(self):
        r=self.run_compiler(); self.assertEqual(r.returncode,0,r.stderr)
        m=json.loads((self.p/'manifest.json').read_text()); self.assertEqual(m['format'], 'sm120-reference-v1')
        self.assertEqual(m['shards'][0]['sha256'], hashlib.sha256((self.p/'one.safetensors').read_bytes()).hexdigest())
        self.assertEqual(m['tensors']['weight']['shape'], [2])
    def test_cpp_reads_bf16_and_rejects_bad_shape(self):
        source=self.p/'test.cpp'; exe=self.p/'test'
        source.write_text('''#include "engine/model_formats/model.hpp"\n#include <cassert>\nint main(int argc, char **argv) { (void)argc; sm120::Model m(argv[1]); auto x=m.tensor("weight",{2}); assert(x[0]==1.0f && x[1]==-2.0f); assert(m.number("hidden_size",0)==2 && m.number("missing",7)==7); try { m.tensor("weight",{1}); return 1; } catch (const std::exception&) {} }''')
        c=subprocess.run(['g++','-std=c++17','-Wall','-Wextra','-Werror','-I',str(ROOT),str(source),'-o',str(exe)],capture_output=True,text=True)
        self.assertEqual(c.returncode,0,c.stderr)
        p=subprocess.run([str(exe),str(self.p)], capture_output=True,text=True); self.assertEqual(p.returncode,0,p.stderr)
        shard(self.p/'two.safetensors', {'other':([1], [0x4000])})
        (self.p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'weight':'one.safetensors','other':'two.safetensors'}}))
        p=subprocess.run([str(exe),str(self.p)], capture_output=True,text=True); self.assertEqual(p.returncode,0,p.stderr)
        (self.p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'weight':'../one.safetensors'}}))
        p=subprocess.run([str(exe),str(self.p)], capture_output=True,text=True); self.assertNotEqual(p.returncode,0)
    def test_rejects_invalid_offsets(self):
        p=self.p/'one.safetensors'; h=json.dumps({'weight':{'dtype':'BF16','shape':[2],'data_offsets':[0,9]}}).encode(); p.write_bytes(struct.pack('<Q',len(h))+h+b'1234')
        self.assertNotEqual(self.run_compiler().returncode,0)
    def test_rejects_non_qwen_architecture(self):
        (self.p/'config.json').write_text('{"model_type":"other"}')
        self.assertNotEqual(self.run_compiler().returncode,0)
    def test_rejects_index_mismatch(self):
        (self.p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'absent':'one.safetensors'}}))
        self.assertNotEqual(self.run_compiler().returncode,0)
    def test_rejects_index_path_escape(self):
        (self.p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'weight':'../one.safetensors'}}))
        self.assertNotEqual(self.run_compiler().returncode,0)
    def test_indexed_shards(self):
        shard(self.p/'two.safetensors', {'other':([1], [0x4000])})
        (self.p/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{'weight':'one.safetensors','other':'two.safetensors'}}))
        r=self.run_compiler(); self.assertEqual(r.returncode,0,r.stderr)
        self.assertEqual(len(json.loads((self.p/'manifest.json').read_text())['shards']),2)
if __name__ == '__main__': unittest.main()
