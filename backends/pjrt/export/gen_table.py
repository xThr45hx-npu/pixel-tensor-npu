# writes table.inc from the header: functions defined in pjrt_g6.c go in, all others answer UNIMPLEMENTED with their name (developer tool)
import re,sys
h=open(sys.argv[1]).read(); c=open(sys.argv[2]).read()
body=re.sub(r'//[^\n]*','',re.search(r'typedef struct PJRT_Api \{(.*?)\n\} PJRT_Api;',h,re.S).group(1))
names=re.findall(r'_PJRT_API_STRUCT_FIELD\(\s*(PJRT_\w+)\s*\)',body)
have=set(re.findall(r'^F\((\w+)\)',c,re.M))|{'Error_Destroy','Error_Message'}
out=[]; fill=[]
for n in names:
    s=n[5:]
    if s in have: fill.append(f'  t->{n} = {s};')
    else: out.append(f'static PJRT_Error *no_{s}(PJRT_{s}_Args *a) {{ (void)a; return err(PJRT_Error_Code_UNIMPLEMENTED, "{n} is not built yet in pjrt_g6"); }}'); fill.append(f'  t->{n} = no_{s};')
print('\n'.join(out)); print('static void fill(PJRT_Api *t) {\n  t->struct_size = PJRT_Api_STRUCT_SIZE; t->pjrt_api_version = (PJRT_Api_Version){ .struct_size = PJRT_Api_Version_STRUCT_SIZE, .major_version = PJRT_API_MAJOR, .minor_version = PJRT_API_MINOR };'); print('\n'.join(fill)); print('}')
print(len(names),'functions,',len([n for n in names if n[5:] in have]),'built; unknown names:',have-{n[5:] for n in names},file=sys.stderr)
