from bench import *
src=lab/'base'
profile=lab/'pgo'
profile.mkdir(exist_ok=True)
tool=Path(sp.check_output(['rustc','--print','sysroot'],text=True).strip())/'lib/rustlib/x86_64-pc-windows-msvc/bin/llvm-profdata.exe'
for name,flags,lto,units in [('orig','',None,None),('cpu','-Ctarget-cpu=native',None,None),('unit','',None,'1'),('thin','','thin',None),('fat','','fat','1'),('gen',f'-Cprofile-generate={profile}',None,None),('pgo',f'-Cprofile-use={profile}/train.profdata',None,None)]:
    os.environ['RUSTFLAGS']=flags
    for key,v in [('CARGO_PROFILE_RELEASE_LTO',lto),('CARGO_PROFILE_RELEASE_CODEGEN_UNITS',units)]:
        if v:os.environ[key]=v
        else:os.environ.pop(key,None)
    build(src,name)
    if name=='gen':
        for m,n in [('zero',350),('50000nodes',4)]:
            sp.run([lab/'gen.exe',root/'models/zero-roll-s101-V74.bin','9006000',str(n),'4',m,'81006000','--int16'],stdout=sp.DEVNULL,check=True)
        sp.run([tool,'merge','-o',profile/'train.profdata',*profile.glob('*.profraw')],check=True)
