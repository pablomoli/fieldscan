# fieldscan

Positions football players on the field from drone video.

Each frame resects itself off the field markings (yard lines, numbers, hash marks), then each player's feet are
projected onto the field plane, giving a top-down position in yards and, from that, distance and speed per player.
One camera and a known ground surface: resection, not triangulation.

Status: early spike. Footage is not stored in this repo.
