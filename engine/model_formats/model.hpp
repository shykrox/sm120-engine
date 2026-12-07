#pragma once
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace sm120 {
namespace detail {
struct Json {
    enum Type { null, boolean, number, string, array, object } type = null;
    std::string text;
    std::vector<Json> list;
    std::map<std::string, Json> fields;
    const Json& at(const std::string& k) const { if(type!=object) throw std::runtime_error("expected JSON object"); return fields.at(k); }
    std::string str() const { if(type!=string) throw std::runtime_error("expected JSON string"); return text; }
    size_t integer() const { if(type!=number || text.empty() || text.find_first_not_of("0123456789")!=std::string::npos) throw std::runtime_error("expected unsigned integer"); size_t v=0; for(char c:text) { auto d=static_cast<size_t>(c-'0'); if(v>(std::numeric_limits<size_t>::max()-d)/10) throw std::runtime_error("integer overflow"); v=v*10+d; } return v; }
};
class Parser {
    const std::string& s; size_t p=0; int depth=0;
    void ws(){ while(p<s.size() && (s[p]==' '||s[p]=='\t'||s[p]=='\n'||s[p]=='\r')) ++p; }
    char take(){ if(p==s.size()) throw std::runtime_error("truncated JSON"); return s[p++]; }
    bool consume(char c){ ws(); if(p<s.size() && s[p]==c){++p; return true;} return false; }
    static int hex(char c){ if(c>='0'&&c<='9') return c-'0'; if(c>='a'&&c<='f') return c-'a'+10; if(c>='A'&&c<='F') return c-'A'+10; throw std::runtime_error("invalid unicode escape"); }
    unsigned code(){ unsigned v=0; for(int i=0;i<4;i++) v=(v<<4)|static_cast<unsigned>(hex(take())); return v; }
    static void utf8(std::string& out,unsigned c){ if(c<128) out+=static_cast<char>(c); else if(c<2048){out+=static_cast<char>(0xc0|(c>>6)); out+=static_cast<char>(0x80|(c&63));} else if(c<65536){out+=static_cast<char>(0xe0|(c>>12)); out+=static_cast<char>(0x80|((c>>6)&63)); out+=static_cast<char>(0x80|(c&63));} else {out+=static_cast<char>(0xf0|(c>>18)); out+=static_cast<char>(0x80|((c>>12)&63)); out+=static_cast<char>(0x80|((c>>6)&63)); out+=static_cast<char>(0x80|(c&63));} }
    std::string quoted(){ if(take()!='"') throw std::runtime_error("expected string"); std::string out; while(true){ unsigned char c=static_cast<unsigned char>(take()); if(c=='"') return out; if(c<32) throw std::runtime_error("invalid string"); if(c!='\\'){out+=static_cast<char>(c); continue;} char e=take(); switch(e){case '"':case '\\':case '/': out+=e; break; case 'b':out+='\b';break;case 'f':out+='\f';break;case 'n':out+='\n';break;case 'r':out+='\r';break;case 't':out+='\t';break;case 'u': {unsigned v=code(); if(v>=0xd800&&v<=0xdbff){ if(take()!='\\'||take()!='u') throw std::runtime_error("invalid surrogate"); unsigned low=code(); if(low<0xdc00||low>0xdfff) throw std::runtime_error("invalid surrogate"); v=0x10000+((v-0xd800)<<10)+(low-0xdc00); } else if(v>=0xdc00&&v<=0xdfff) throw std::runtime_error("invalid surrogate"); utf8(out,v); break;} default:throw std::runtime_error("invalid escape");} } }
    Json value(){ ws(); if(++depth>128) throw std::runtime_error("JSON nesting too deep"); Json j; if(p==s.size()) throw std::runtime_error("truncated JSON"); char c=s[p];
        if(c=='{'){++p;j.type=Json::object; if(!consume('}')) for(;;){ws();auto k=quoted();if(!consume(':')) throw std::runtime_error("missing colon");auto v=value();if(!j.fields.emplace(k,std::move(v)).second) throw std::runtime_error("duplicate JSON key");if(consume('}')) break;if(!consume(',')) throw std::runtime_error("missing comma");}}
        else if(c=='['){++p;j.type=Json::array;if(!consume(']')) for(;;){j.list.push_back(value());if(consume(']')) break;if(!consume(',')) throw std::runtime_error("missing comma");}}
        else if(c=='"'){j.type=Json::string;j.text=quoted();}
        else if(c=='t'||c=='f'||c=='n'){std::string x=c=='t'?"true":c=='f'?"false":"null";if(s.compare(p,x.size(),x)) throw std::runtime_error("invalid literal");p+=x.size();j.type=c=='n'?Json::null:Json::boolean;j.text=x;}
        else {j.type=Json::number; size_t start=p;if(s[p]=='-') ++p; if(p==s.size()) throw std::runtime_error("invalid number"); if(s[p]=='0') ++p;else {if(s[p]<'1'||s[p]>'9') throw std::runtime_error("invalid number");while(p<s.size() && s[p]>='0'&&s[p]<='9') ++p;} if(p<s.size() && s[p]=='.'){++p;size_t d=p;while(p<s.size()&&s[p]>='0'&&s[p]<='9') ++p;if(p==d) throw std::runtime_error("invalid fraction");} if(p<s.size()&&(s[p]=='e'||s[p]=='E')){++p;if(p<s.size()&&(s[p]=='+'||s[p]=='-')) ++p;size_t d=p;while(p<s.size()&&s[p]>='0'&&s[p]<='9') ++p;if(p==d) throw std::runtime_error("invalid exponent");}j.text=s.substr(start,p-start);}
        --depth;return j; }
public: explicit Parser(const std::string& input):s(input){} Json parse(){auto j=value();ws();if(p!=s.size()) throw std::runtime_error("trailing JSON");return j;}
};
inline std::string read_text(const std::filesystem::path& path, size_t limit=100000000){ auto n=std::filesystem::file_size(path); if(n>limit) throw std::runtime_error("JSON too large"); std::ifstream f(path,std::ios::binary); if(!f) throw std::runtime_error("cannot open JSON"); std::string s(static_cast<size_t>(n),'\0'); if(n && !f.read(&s[0],static_cast<std::streamsize>(n))) throw std::runtime_error("cannot read JSON"); return s; }
inline Json parse(const std::string& s){return Parser(s).parse();}
inline std::filesystem::path shard_path(const std::filesystem::path& root,const std::string& name){std::filesystem::path n(name);if(name.empty()||n.filename()!=n||name=="."||name=="..") throw std::runtime_error("invalid shard path");auto p=std::filesystem::canonical(root/n);if(p.parent_path()!=root) throw std::runtime_error("shard escapes model directory");return p;}
}
enum class ModelKind { qwen3, dflash2 };

struct Model {
    detail::Json config;
private:
    struct Entry { std::filesystem::path path; std::vector<size_t> shape; size_t offset, bytes; };
    std::filesystem::path root;
    std::map<std::string,Entry> tensors;
    void load_shard(const std::string& filename,const std::map<std::string,std::string>* mapping,
                    size_t base=0,size_t length=0){
        auto path=detail::shard_path(root,filename); auto file_size=std::filesystem::file_size(path);
        if(base>file_size || (length && length>file_size-base)) throw std::runtime_error("invalid shard section");
        size_t total=length ? length : file_size-base;
        std::ifstream f(path,std::ios::binary); if(!f || base>static_cast<size_t>(std::numeric_limits<std::streamoff>::max()) || !f.seekg(static_cast<std::streamoff>(base))) throw std::runtime_error("cannot open shard"); unsigned char b[8]; if(!f.read(reinterpret_cast<char*>(b),8)) throw std::runtime_error("truncated shard"); uint64_t n=0;for(int i=0;i<8;i++) n|=uint64_t(b[i])<<(8*i); if(n>100000000 || total<8 || n>total-8) throw std::runtime_error("invalid header length");std::string text(static_cast<size_t>(n),'\0'); if(n && !f.read(&text[0],static_cast<std::streamsize>(n))) throw std::runtime_error("truncated header"); auto header=detail::parse(text); if(header.type!=detail::Json::object) throw std::runtime_error("invalid shard header");std::vector<std::pair<size_t,size_t>> ranges;
        for(const auto& item:header.fields){const auto& name=item.first;if(name=="__metadata__") continue;if(mapping && (mapping->find(name)==mapping->end()||mapping->at(name)!=filename)) throw std::runtime_error("index mismatch");const auto& v=item.second;if(v.at("dtype").str()!="BF16") throw std::runtime_error("expected BF16");const auto& dims=v.at("shape");const auto& offs=v.at("data_offsets");if(dims.type!=detail::Json::array||offs.type!=detail::Json::array||offs.list.size()!=2) throw std::runtime_error("invalid tensor descriptor");Entry e; e.path=path;size_t count=1;for(const auto& dim:dims.list){size_t d=dim.integer();if(d && count>std::numeric_limits<size_t>::max()/d) throw std::runtime_error("shape overflow");count*=d;e.shape.push_back(d);}size_t a=offs.list[0].integer(), z=offs.list[1].integer();if(count>std::numeric_limits<size_t>::max()/2 || z<a || z-a!=count*2 || z>total-8-n || a>std::numeric_limits<size_t>::max()-8-n) throw std::runtime_error("invalid tensor range");if(base>std::numeric_limits<size_t>::max()-(8+n+a)) throw std::runtime_error("shard offset overflow");e.offset=base+static_cast<size_t>(8+n+a);e.bytes=z-a;ranges.emplace_back(a,z);if(!tensors.emplace(name,std::move(e)).second) throw std::runtime_error("duplicate tensor");}
        std::sort(ranges.begin(),ranges.end()); size_t cursor=0;for(auto r:ranges){if(r.first!=cursor) throw std::runtime_error("overlap or gap");cursor=r.second;}if(cursor!=total-8-n) throw std::runtime_error("unclaimed payload");
    }
    void validate_config() const {
        for (const char* key : {"attention_bias", "use_sliding_window"}) {
            auto field = config.fields.find(key);
            if (field != config.fields.end() &&
                (field->second.type != detail::Json::boolean || field->second.text != "false"))
                throw std::runtime_error(std::string("unsupported config: ") + key);
        }
        for (const char* key : {"rope_scaling", "sliding_window"}) {
            auto field = config.fields.find(key);
            if (field != config.fields.end() && field->second.type != detail::Json::null)
                throw std::runtime_error(std::string("unsupported config: ") + key);
        }
        auto activation = config.fields.find("hidden_act");
        if (activation != config.fields.end() && activation->second.str() != "silu")
            throw std::runtime_error("unsupported activation");
    }
public:
    explicit Model(std::filesystem::path path, ModelKind kind = ModelKind::qwen3):root(std::filesystem::canonical(path)) {
        config=detail::parse(detail::read_text(root/"config.json"));
        if (kind == ModelKind::qwen3) {
            if (config.at("model_type").str() != "qwen3") throw std::runtime_error("unsupported model type");
            validate_config();
        } else if (config.at("speculators_model_type").str() != "dflash2") {
            throw std::runtime_error("unsupported draft model type");
        }
        auto index=root/"model.safetensors.index.json";if(std::filesystem::exists(index)){auto doc=detail::parse(detail::read_text(index));const auto& wm=doc.at("weight_map");if(wm.type!=detail::Json::object||wm.fields.empty()) throw std::runtime_error("invalid index");std::map<std::string,std::string> mapping;std::map<std::string,bool> files;for(const auto& item:wm.fields){auto name=item.second.str();mapping.emplace(item.first,name);files[name]=true;}for(const auto& file:files) load_shard(file.first,&mapping);if(tensors.size()!=mapping.size()) throw std::runtime_error("index coverage mismatch");}else{std::vector<std::string> files;for(const auto& e:std::filesystem::directory_iterator(root)) if(e.path().extension()==".safetensors") files.push_back(e.path().filename().string());if(files.size()!=1) throw std::runtime_error("expected one shard or index");load_shard(files[0],nullptr);} }
    // A read-only view over a Safetensors section in an existing container.
    Model(std::filesystem::path file, size_t offset, size_t bytes, detail::Json draft_config)
        : config(std::move(draft_config)), root(std::filesystem::canonical(file).parent_path()) {
        if (!bytes) throw std::invalid_argument("empty Safetensors section");
        load_shard(std::filesystem::canonical(file).filename().string(), nullptr, offset, bytes);
    }
    double number(const std::string& key,double fallback) const {if(config.type!=detail::Json::object) throw std::runtime_error("invalid config");auto i=config.fields.find(key);if(i==config.fields.end()) return fallback;if(i->second.type==detail::Json::boolean && key=="tie_word_embeddings") return i->second.text=="true";if(i->second.type!=detail::Json::number) throw std::runtime_error("config value is not a number: "+key);double n=std::stod(i->second.text);if(!std::isfinite(n)) throw std::runtime_error("config number not finite");return n;}
    template<class Consumer>
    void read_tensor_bf16(const std::string& name, const std::vector<size_t>& expected_shape,
                          unsigned char* buffer, size_t buffer_size, Consumer&& consume) const {
        const auto& e = tensors.at(name);
        if (e.shape != expected_shape) throw std::runtime_error("tensor shape mismatch: " + name);
        if (!buffer || buffer_size < 2 || buffer_size % 2 ||
            buffer_size > static_cast<size_t>(std::numeric_limits<std::streamsize>::max()))
            throw std::invalid_argument("invalid BF16 read buffer");
        std::ifstream file(e.path, std::ios::binary);
        if (!file || e.offset > static_cast<size_t>(std::numeric_limits<std::streamoff>::max()) ||
            !file.seekg(static_cast<std::streamoff>(e.offset)))
            throw std::runtime_error("cannot open tensor: " + name);
        for (size_t offset = 0; offset < e.bytes;) {
            const size_t count = std::min(buffer_size, e.bytes - offset);
            if (!file.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(count)))
                throw std::runtime_error("truncated tensor: " + name);
            consume(offset, static_cast<const unsigned char*>(buffer), count);
            offset += count;
        }
    }
    std::vector<float> tensor(std::string name,std::vector<size_t> expected_shape) const {const auto& e=tensors.at(name);if(e.shape!=expected_shape) throw std::runtime_error("tensor shape mismatch: "+name);std::ifstream f(e.path,std::ios::binary);if(!f || e.offset>static_cast<size_t>(std::numeric_limits<std::streamoff>::max())) throw std::runtime_error("cannot open tensor");f.seekg(static_cast<std::streamoff>(e.offset));std::vector<unsigned char> data(e.bytes);if(e.bytes && !f.read(reinterpret_cast<char*>(data.data()),static_cast<std::streamsize>(e.bytes))) throw std::runtime_error("truncated tensor");std::vector<float> result(e.bytes/2);for(size_t i=0;i<result.size();++i){uint32_t bits=(uint32_t(data[2*i]) | (uint32_t(data[2*i+1])<<8))<<16;std::memcpy(&result[i],&bits,4);}return result;}
};
}
