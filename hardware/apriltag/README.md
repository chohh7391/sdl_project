# AprilTag 보드 (손목·측면 카메라 캘리브레이션)

tag36h11, 태그(검은 정사각형) 70 mm, 간격 87.5 mm. 1쪽은 보드(id 10–15, 2열 × 3행, 위에서부터
10 11 / 12 13 / 14 15), 2쪽은 비커·플라스크용 태그(id 0, 1)다. 형상은 cho_camera_calibration의
`config/tag_board_70mm.yaml`에 있다.

| 파일 | 인쇄 방법 |
|---|---|
| `tag36h11_board_70mm_a4.pdf` | **이 PC의 프린터 전용.** 그 프린터는 A4를 91.92 %로 줄여 찍으므로 PDF를 미리 키워 두었다(종이 위 76.15 mm). 지금까지 써 온 방식 그대로 인쇄한다. 100 %로 정확히 찍는 프린터에서는 태그가 76 mm가 된다. |
| `tag36h11_board_70mm_a4_actual_size.pdf` | **다른 프린터용.** 실제 크기로 그렸다. 인쇄 대화상자에서 "실제 크기 / 100 %"를 고르고, "페이지에 맞춤"을 끈다. |

두 PDF 모두 300 dpi로 렌더링해서 OpenCV(DICT_APRILTAG_36h11)로 여섯 태그를 다 검출했다(2026-12-03).
변의 길이는 원본 76.15 mm, 실제 크기판 70.0 mm였고, 간격은 87.5 mm(원본은 95.2 mm)였다.

**인쇄한 뒤에는 반드시 잰다.**
- 왼쪽 여백의 자가 100.0 mm인지 본다.
- 네 모서리 십자표 사이가 175.0 × 262.5 mm인지 본다.
- 검은 정사각형 하나가 70.0 mm인지 본다.
- 다르면 그 보드는 쓰지 않는다. 캘리브레이션의 거리 척도가 그 비율만큼 틀어진다.

실제 크기판은 `make_tag_board.py`에서 `DRIVER_SCALE = 1.0`으로 바꾸고, 여백의 안내문을 고치고,
여백 글씨를 6 mm 안쪽으로 옮겨서 만들었다. 프린터 여백이 5 mm 이상이어도 잘리지 않게 하려는 것이다.

보드를 테이블의 같은 자리에 다시 붙일 때는 `scripts/real_cell/board_place.py`를 쓴다(TOOL_CHANGE.md §7).

## 보드 + 비커 A, B, C (2026-12-04)

`make_beaker_tags.py`로 만든다. 1쪽은 위와 같은 보드(id 10–15)이고, 2쪽은 세 비커 태그다(`three_beakers.yaml`).

| 비커 | 이름 | tag36h11 id |
|---|---|---|
| A | beaker1 | 0 |
| B | beaker2 | 1 |
| C | beaker3 | 2 |

| 파일 | 인쇄 방법 |
|---|---|
| `tag36h11_board_beakers_ABC_a4.pdf` | **이 PC의 프린터 전용**, 지금까지 하던 대로 인쇄한다 (91.92 % 미리 보정) |
| `tag36h11_board_beakers_ABC_a4_actual_size.pdf` | 다른 프린터용. "실제 크기 / 100 %"로 인쇄한다 |

- 300 dpi로 렌더링해서 OpenCV로 아홉 태그를 모두 검출했다.
  - 변의 길이는 원본 76.0 mm, 실제 크기판 69.9 mm다.
  - 보드 쪽은 기존 PDF와 모서리 좌표가 0.00 mm 차이로 같다.
- 비커 태그는 모서리 십자표대로 87.5 mm 판으로 잘라 `hardware/tag_mount`의 88 mm 판에 붙인다.
- **인쇄 기준 아래 변이 bridge(비커) 쪽**이다(`grasp_offset [0, -0.110, 0]`). 판 아래에 같은 안내가 찍혀 있고, 잘라 내면 없어진다.
- 인쇄한 뒤 자(100 mm)와 정사각형 하나(70.0 mm)를 잰다.

```bash
APRILTAG_LIB=/opt/ros/humble/lib/x86_64-linux-gnu/libapriltag.so.3 python3 make_beaker_tags.py prescaled
APRILTAG_LIB=/opt/ros/humble/lib/x86_64-linux-gnu/libapriltag.so.3 python3 make_beaker_tags.py actual
```

### 비커 태그만 (beaker1, 2, 3 — 2026-12-05)

`--beakers-only`를 붙이면 보드 없이 위 2쪽만 A4 한 장으로 나온다. 제목은 인식 이름(beaker1/2/3)이 먼저다.

| 파일 | 인쇄 방법 |
|---|---|
| `tag36h11_beakers_123_a4.pdf` | **이 PC의 프린터 전용** (91.92 % 미리 보정) |
| `tag36h11_beakers_123_a4_actual_size.pdf` | 다른 프린터용, "실제 크기 / 100 %" |

- 300 dpi로 렌더링해서 OpenCV로 id 0, 1, 2를 모두 검출했다. 인쇄 후 변 길이는 69.9 mm로 계산됐다.
- 옵션을 빼고 다시 만든 ABC 두 쪽짜리 PDF는 기존 파일과 픽셀 단위로 같다.

```bash
APRILTAG_LIB=/opt/ros/humble/lib/x86_64-linux-gnu/libapriltag.so.3 python3 make_beaker_tags.py prescaled --beakers-only
APRILTAG_LIB=/opt/ros/humble/lib/x86_64-linux-gnu/libapriltag.so.3 python3 make_beaker_tags.py actual --beakers-only
```
