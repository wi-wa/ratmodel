from download import *
import itertools
def sorted_files(name):
 fs=files(name)
 cats=sorted({x['path'].split('/')[0] for x in fs}-{'Markdown'})
 arrays=[[x for x in fs if x['path'].startswith(c+'/')] for c in cats]
 return [x for group in itertools.zip_longest(*arrays) for x in group if x]
bulk(sorted_files('stack_ids')+sorted_files('stack'),16)
