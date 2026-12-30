"""Writes stool.step: a small object to try `flatpack assemble` on. Run: uv run python models/stool.py"""

from pathlib import Path

import cadquery as cq

SEAT, LEG, HIGH = 320, 36, 420
AT = SEAT / 2 - 45

seat = cq.Workplane().box(SEAT, SEAT, 28).edges('|Z').fillet(40).faces('>Z').edges().fillet(6)
seat = seat.faces('>Z').workplane().rect(2 * AT, 2 * AT, forConstruction=True).vertices().cboreHole(8.5, 16, 8)
leg = cq.Workplane().circle(LEG / 2).extrude(HIGH).faces('>Z').workplane().hole(6.5, 60)
leg = leg.faces('<Z').edges().chamfer(4).cut(cq.Workplane('XZ', origin=(0, LEG, 130)).circle(8.2).extrude(LEG * 2 - 18))
bar = cq.Workplane('XZ').circle(8).extrude(2 * AT - LEG + 34, both=False)
screw = cq.Workplane().circle(7.5).extrude(6).faces('<Z').workplane().circle(3).extrude(55)
screw = screw.faces('>Z').workplane().polygon(6, 7).cutBlind(-3)

stool = cq.Assembly(name='stool')
stool.add(seat, name='seat', loc=cq.Location((0, 0, HIGH + 14)))
for n, (x, y) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
    stool.add(leg, name=f'leg {n + 1}', loc=cq.Location((x * AT, y * AT, 0), (0, 0, 1), 0 if y < 0 else 180))
    stool.add(screw, name=f'screw {n + 1}', loc=cq.Location((x * AT, y * AT, HIGH + 20)))
for n, x in enumerate((-1, 1)):
    stool.add(bar, name=f'bar {n + 1}', loc=cq.Location((x * AT, AT - LEG / 2 + 17, 130)))
out = Path(__file__).with_suffix('.step')
stool.export(str(out))
print(out)
