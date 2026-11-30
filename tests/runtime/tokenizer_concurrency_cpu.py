import ast,concurrent.futures,hashlib,importlib.util,json,sys,threading,time,types
import copy
from collections import OrderedDict
from pathlib import Path
import orjson
from tokenizers import Tokenizer,models,pre_tokenizers
from transformers import PreTrainedTokenizerFast

import os
from unittest.mock import patch
root=Path(__file__).resolve().parents[2]
upstream=Path(os.environ['SGLANG_SOURCE_ROOT'])
src=upstream/'python/sglang/srt/entrypoints/openai/serving_chat.py'
source=src.read_text(encoding='utf-8')
node=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='OpenAIServingChat')
method=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name=='_render_and_encode_chat_template')
ns={'orjson':orjson,'_CHAT_TEMPLATE_CACHE_MAX_SIZE':128,'parallel_prompt_encode':lambda tok,text,kw:tok.encode(text,**kw),
    'copy':copy,'ThinkingMode':types.SimpleNamespace(THINKING='thinking',CHAT='chat'),
    'envs':types.SimpleNamespace(SGLANG_DEFAULT_THINKING=types.SimpleNamespace(get=lambda:False)),
    'normalize_assistant_tool_call_arguments':lambda *args,**kwargs:None,
    'normalize_tool_content':lambda role,content:content,
    'process_content_for_template_format':lambda message,*args,**kwargs:message,
    'MessageProcessingResult':types.SimpleNamespace,'_CHAT_TEMPLATE_CLIENT_ERRORS':(TypeError,ValueError)}
exec(compile('from __future__ import annotations\n'+ast.unparse(method),str(src),'exec'),ns)
raw=ns['_render_and_encode_chat_template']
for name in ('_apply_jinja_template','_handle_last_assistant_message','_append_assistant_prefix_to_prompt_ids'):
    selected=next(n for n in node.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile('from __future__ import annotations\n'+ast.unparse(selected),str(src),'exec'),ns)
backend=Tokenizer(models.WordLevel({'[UNK]':0,'hello':1,'world':2,'user':3,'assistant':4},unk_token='[UNK]'))
backend.pre_tokenizer=pre_tokenizers.Whitespace()
tokenizer=PreTrainedTokenizerFast(tokenizer_object=backend,unk_token='[UNK]',pad_token='[UNK]')
tokenizer.chat_template="{% for message in messages %}{{message['role']}} {{message['content']}} {% endfor %}{% if add_generation_prompt %}assistant{% endif %}"

def init(self,tok,model_type='glm5_next'):
    self.tokenizer_manager=types.SimpleNamespace(tokenizer=tok,model_config=types.SimpleNamespace(hf_config=types.SimpleNamespace(model_type=model_type)))
    self._chat_template_cache=OrderedDict()
    self._prompt_text_round_trip_is_lossy=False
    self.chat_encoding_spec=None
    self._tokenizer_auto_adds_specials=False
    self.template_manager=types.SimpleNamespace(jinja_template_content_format='openai',jinja_template_may_reorder_tool_results=False,reasoning_config=None)

def make():
    attrs={'__init__':types.FunctionType(init.__code__,init.__globals__,argdefs=init.__defaults__),'_render_and_encode_chat_template':types.FunctionType(raw.__code__,raw.__globals__),
           '_encode_messages':lambda self,*args,**kwargs:None}
    for name in ('_apply_jinja_template','_handle_last_assistant_message','_append_assistant_prefix_to_prompt_ids'):
        attrs[name]=types.FunctionType(ns[name].__code__,ns[name].__globals__)
    return type('OpenAIServingChat',(),attrs)
messages=[{'role':'user','content':'hello world '*8192}]
kwargs=dict(tools=None,template_kwargs={},encode_kwargs={'add_special_tokens':False},use_cache=False)
baseline=make()(tokenizer)
expected=baseline._render_and_encode_chat_template(messages,**kwargs)
def stress(service,n=64,operation=None,gold=None):
    gate=threading.Barrier(8)
    stop=threading.Event()
    background_errors=[]
    def processor():
        while not stop.is_set():
            try:
                service.tokenizer_manager.tokenizer(['hello world '*8192,'hello'],padding=True)
            except Exception as exc:
                background_errors.append(type(exc).__name__+': '+str(exc))
    writer=threading.Thread(target=processor)
    writer.start()
    def work(i):
        if i<8: gate.wait(timeout=30)
        try:
            if operation is None:
                result=service._render_and_encode_chat_template(messages,**kwargs)
                assert result==expected
            else:
                result=operation(service)
                assert result==gold
            return None
        except Exception as exc:
            return type(exc).__name__+': '+str(exc)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            errors=[x for x in pool.map(work,range(n)) if x]
    finally:
        stop.set();writer.join(timeout=30)
    assert not writer.is_alive()
    return errors+background_errors
before=stress(baseline)
spec=importlib.util.spec_from_file_location('isolation',root/'hcu_sglang/tokenizer_concurrency.py')
fix=importlib.util.module_from_spec(spec); spec.loader.exec_module(fix)
spec=importlib.util.spec_from_file_location('native_hooks',upstream/'python/sglang/srt/plugins/hook_registry.py')
hooks=importlib.util.module_from_spec(spec); spec.loader.exec_module(hooks)
module=types.ModuleType('sglang.srt.entrypoints.openai.serving_chat')
module.OpenAIServingChat=make()
modules={'sglang.srt.entrypoints.openai.serving_chat':module,'sglang.srt.plugins.hook_registry':hooks}
for name in ('sglang','sglang.srt','sglang.srt.entrypoints','sglang.srt.entrypoints.openai','sglang.srt.plugins','hcu_sglang','hcu_sglang.utils'):
    p=types.ModuleType(name);p.__path__=[];modules[name]=p
d=types.ModuleType('hcu_sglang.utils.detection');d.is_hcu=lambda:True;modules[d.__name__]=d
with patch.dict(sys.modules,modules):
    fix.register_hooks()
    hooks.HookRegistry.apply_hooks()
    fixed=module.OpenAIServingChat(tokenizer)
assert hasattr(fixed,'_hcu_chat_tokenizer_local')
fallback=module.OpenAIServingChat(tokenizer,model_type='other_model')
fix.around_initialize(lambda self:None,fallback)
assert not hasattr(fallback,'_hcu_chat_tokenizer_local')
assert fix.around_render(lambda self:'original',fallback)=='original'
after=stress(fixed,128)
assert not after,after
request_messages=[('user','hello world '*8192),('assistant','hello world '*8192)]
request=types.SimpleNamespace(
    messages=[types.SimpleNamespace(model_dump=lambda role=role,content=content:{'role':role,'content':content})
              for role,content in request_messages],
    continue_final_message=True,chat_template_kwargs={},reasoning_effort=None,stop=None)
def chat_request(service):
    return vars(service._apply_jinja_template(request,None,True))
chat_gold=chat_request(make()(copy.deepcopy(tokenizer)))
render_only_type=make()
render_only_type._render_and_encode_chat_template=lambda self,*args,**kw:fix.around_render(raw,self,*args,**kw)
render_only=render_only_type(copy.deepcopy(tokenizer))
fix.around_initialize(lambda self:None,render_only)
before_scope=stress(render_only,64,chat_request,chat_gold)
after_scope=stress(fixed,128,chat_request,chat_gold)
assert not after_scope,after_scope
shared = render_only.tokenizer_manager.tokenizer
with patch.object(shared, "encode", wraps=shared.encode) as encode:
    assert chat_request(render_only) == chat_gold
    encode.assert_called_once_with(request_messages[-1][1])
with patch.object(tokenizer, "encode", wraps=tokenizer.encode) as encode:
    assert chat_request(fixed) == chat_gold
    encode.assert_not_called()
private=fixed._hcu_chat_tokenizer_local.view
assert private._hcu_chat_tokenizer_isolated
assert fix.around_render(lambda self:self,private) is private
for lossy in (False,True):
    fixed._prompt_text_round_trip_is_lossy=lossy
    reference=make()(tokenizer)
    reference._prompt_text_round_trip_is_lossy=lossy
    for cache in (False,True):
        opts=dict(kwargs,use_cache=cache)
        gold=reference._render_and_encode_chat_template(messages,**opts)
        got=fixed._render_and_encode_chat_template(messages,**opts)
        assert got==gold
        got[0].append(-99)
        assert fixed._render_and_encode_chat_template(messages,**opts)==gold
assert tokenizer._tokenizer is not fixed._hcu_chat_tokenizer_local.view.tokenizer_manager.tokenizer._tokenizer
assert not fixed._chat_template_cache
report={'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'actual_upstream_render_method':True,'actual_hf_fast_tokenizer':True,'baseline_requests':64,'baseline_errors':len(before),'baseline_examples':before[:3],'fixed_requests':128,'fixed_errors':len(after),'threads':8,'token_ids_equal':True,'cache_and_lossy_branches':True,'actual_hook_registry_register_apply':True,'other_model_fallback':True,'gpu_service_test':'pending_for_final_hook_packaging','scope':'actual render vs one shared multimodal-style padding encoder; other call sites not patched'}
report.update(actual_upstream_jinja_request_entry=True,continue_final_message=True,
              multimodal_decode_branch=True,render_only_scope_errors=len(before_scope),
              fixed_request_entry_requests=128,fixed_request_entry_errors=len(after_scope),
              nested_hooks_reuse_tokenizer=True,scope='Jinja request preprocessing, render, assistant-prefix encode and prompt decode versus shared padding writer; response streaming not covered')

print(json.dumps(report,indent=2),flush=True)
