import pathlib
import sys

p = pathlib.Path(sys.argv[1])
s = p.read_text()
s = s.replace("map->link = &obj->links.scxVelaOps;\n", "")
s = s.replace("s->map_skel_sz = 32;", "s->map_skel_sz = sizeof(*s->maps);")
s = s.replace("sizeof(*s->maps) > 32 ? sizeof(*s->maps) : 32", "sizeof(*s->maps)")
p.write_text(s)
