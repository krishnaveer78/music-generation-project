import importlib
mods=['numpy','music21','tensorflow','keras','mido','pandas']
for m in mods:
    try:
        mod=importlib.import_module(m)
        print(m,'OK',getattr(mod,'__version__',''))
    except Exception as e:
        print(m,'MISSING',repr(e))
