# 인식을 NUC에서 돌리기 (리비전 2라운드)

카메라 세 대를 제어 PC에 같이 꽂으면 USB가 모자랐다. 2라운드부터는 역할을 나눈다:

| 기기 | 연결 | 돌리는 것 |
|---|---|---|
| **NUC** | 카메라 3대 (side_1 OAK, side_2 D435, wrist D435) | 카메라 드라이버, 카메라 자세(static TF), AprilTag 검출, 물체 pose (`perception_nuc.launch.py`) |
| **제어 PC (노트북)** | FR5, 저울(RS-232), AG-95(USB-RS485) | FR5 bringup(MoveIt, `robot_state_publisher`), 저울 드라이버와 relay, 붓기 컨트롤러, 작업 스크립트 |
| rci-pc | — | Isaac Sim + cuTAMP 플래닝 (기존 그대로, `plan_remote.sh`) |

NUC에서 제어 PC로 넘어가는 것은 pose, visibility, TF뿐이다. 이미지는 넘어가지 않는다: DDS는
구독자가 있는 기기에만 토픽을 보낸다. 그러니 **카메라 영상 보기(RViz 카메라 패널)는 NUC에서**만 한다.

## 1. 설치 (한 번) — 2026-12-01 PN64(ASUS, Ubuntu 22.04.5, ROS 2 Humble)로 한 그대로

1. PN64에서 고정 IP와 SSH만 직접 한다(따옴표 없이, 이더넷 이름은 `nmcli dev`로 확인; PN64는 `enp2s0`):
   ```bash
   sudo apt install -y openssh-server chrony
   sudo nmcli con add type ethernet ifname enp2s0 con-name laptop-link ipv4.method manual ipv4.addresses 10.10.0.2/24 ipv4.never-default yes ipv6.method link-local
   sudo nmcli con up laptop-link
   ```
   노트북 쪽은 `nuc-link` 프로필(USB 어댑터, `10.10.0.1/24`). 노트북에서 `ssh-copy-id home@10.10.0.2`.
2. 나머지 root 작업은 스크립트 두 개(노트북에서, 각각 비밀번호 한 번):
   ```bash
   ssh -t home@10.10.0.2 sudo bash pn64_setup.sh     # 카메라 드라이버·apriltag·image_proc, OAK 권한, hostname pn64, chrony(노트북 시계)
   sudo bash ~/sdl_ws/src/sdl_project/scripts/real_cell/laptop_setup.sh   # 노트북 hostname home, chrony 시간 서버
   ```
3. 소스는 노트북에서 rsync로 옮기고(`~/ros2_ws/src/cho_robot_project`, `~/sdl_ws/src/sdl_project/ros2_cell_ws`;
   각 폴더의 `COPIED_FROM`이 커밋), **인식 패키지만 심볼릭 링크로 모은 `~/perception_ws`** 에서 빌드한다.
   `~/ros2_ws`에서 `--packages-select`로 빌드하면 `cho_bringup_fr5`가 컨트롤러 패키지(실행 의존)를 요구해 실패한다.
   ```bash
   mkdir -p ~/perception_ws/src && cd ~/perception_ws/src
   C=~/ros2_ws/src/cho_robot_project; L=~/sdl_ws/src/sdl_project/ros2_cell_ws/src
   for p in cho_interfaces cho_robot_config cho_bringup/cho_bringup_common cho_description/cho_description_fr5 \
            cho_bringup/cho_bringup_fr5 cho_perception/cho_object_pose cho_sensor/cho_realsense cho_sensor/cho_oak \
            cho_sensor/cho_camera_calibration; do ln -s $C/$p .; done
   for p in sdl_cell_interfaces sdl_cell_bringup sdl_cell_tasks; do ln -s $L/$p .; done
   cd ~/perception_ws && source /opt/ros/humble/setup.bash
   colcon build --symlink-install --cmake-args -DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release
   ```
   실행할 때는 `source ~/perception_ws/install/setup.bash`.
4. 카메라 시리얼(`side_2_serial`, `wrist_serial`)이 바뀌었으면 launch 인자로 준다. 기본값은 노트북에서 쓰던
   `_332322072253`(side_2), `_844212070094`(wrist)이다.

## 2. 네트워크와 DDS

노트북의 내장 LAN은 FR5(192.168.58.2)에 물려 있다. NUC는 **유선으로**, 다음 중 하나로 붙인다.

| 방법 | 어떻게 | 판단 |
|---|---|---|
| **USB-이더넷 어댑터 (권장)** | 노트북에 USB 3.0 기가비트 어댑터 하나, NUC와 케이블 직결, 별도 서브넷(예: 노트북 `10.10.0.1/24`, NUC `10.10.0.2/24`, 게이트웨이 없음) | 로봇 제어 망과 완전히 분리된다. 카메라 3대를 NUC로 옮겨 USB가 비므로 포트 하나는 쓸 수 있다. |
| 스위치 | 노트북 LAN → 기가비트 스위치 ← FR5, NUC. NUC를 192.168.58.x 고정 IP로 | 포트를 안 쓰지만 로봇과 같은 망이라 DDS discovery multicast가 로봇 쪽 포트까지 퍼진다(대개 무해). 스위치는 비관리형 기가비트면 된다. |
| Wi-Fi | — | **권하지 않는다.** 지연이 수~수십 ms씩 튀고 DDS multicast discovery가 불안정하다. wrist 카메라 pose는 노트북의 팔 TF를 이미지 시각에 맞춰 찾아야 해서, 지연이 튀면 TF extrapolation으로 샘플이 버려진다. chrony 오프셋도 유선만큼 작게 안 맞는다. |

rci-pc 플래닝은 지금처럼 Tailscale(인터넷 쪽 연결)로 한다. NUC 연결과는 무관하다.

DDS:
- 두 기기 모두 같은 `ROS_DOMAIN_ID`(예: `export ROS_DOMAIN_ID=7`을 양쪽 `.bashrc`에). rci-pc 플래닝은 원격에서
  자기 domain(100)을 따로 쓰므로 겹치지 않는다.
- 어댑터 직결이면 노트북에 NIC가 둘(로봇, NUC)이 된다. Fast DDS는 기본으로 모든 NIC를 쓰므로 그대로도
  동작한다. 로봇 쪽 NIC로 DDS가 나가지 않게 하려면 Fast DDS XML profile의 interface whitelist에 NUC 쪽
  주소만 넣는다.
- 기본 multicast discovery가 안 되면(서로 `ros2 node list`가 안 보이면) core의 Fast DDS discovery server
  방식을 쓴다: `cho_robot_project/docs/multi_pc.md`, `dds/dds_mode.sh`.

## 3. 시계 맞추기 (chrony) — 필수

wrist 카메라가 본 태그를 base 좌표로 옮기려면, NUC의 pose 노드가 **이미지가 찍힌 시각의 팔 자세**를
노트북에서 온 TF에서 찾는다. 두 시계가 어긋나면 그 차이만큼 다른 시각의 팔 자세를 쓰고,
조회가 실패하면 TF extrapolation으로 샘플이 버려진다.

- 노트북(서버) `/etc/chrony/chrony.conf`에 추가: `allow <서브넷>/24`, `local stratum 10`
- NUC(클라이언트): `server <노트북 IP> iburst prefer`
- `sudo systemctl restart chrony` 후 NUC에서 `chronyc tracking`. **System time 오프셋이 1 ms 안**이어야 한다.

## 4. 실행

NUC:
```bash
source ~/perception_ws/install/setup.bash
ros2 launch sdl_cell_bringup perception_nuc.launch.py                       # beaker1/2/3 세 비커
ros2 launch sdl_cell_bringup perception_nuc.launch.py objects_config:=$(ros2 pkg prefix --share sdl_cell_tasks)/config/perception/pour_beakers.yaml   # 예전 두 비커 셀
```

노트북: FR5 bringup(로봇 TF), 저울, 그리고 이번 run의 D를 붓기 컨트롤러로 넘기는 relay:
```bash
ros2 run sdl_cell_tasks held_vessel_relay --ros-args -p source:=beaker1
ros2 param set /held_vessel_relay source beaker3     # run마다 D가 바뀌면
```

## 5. 확인

노트북에서:
```bash
ros2 topic hz /perception/object_pose/beaker1            # 태그가 보이면 들어온다
ros2 topic echo /perception/object_visibility --once      # 카메라별로 무엇을 보는지
ros2 run tf2_ros tf2_echo base_link wrist_infra1_optical_frame   # 팔 TF(노트북) + 손목 카메라(NUC) 체인
```
- `beaker1/2/3` pose가 노트북에서 RViz에 맞는 자리에 보여야 한다.
- wrist로만 보이는 상황(손목을 비커 위로)에서 pose가 나오고, pose 노드 로그에 extrapolation 경고가 없어야
  시계와 TF가 맞는 것이다.

## 표 (beaker1/2/3)

`sdl_cell_tasks/config/perception/three_beakers.yaml`: `beaker1` tag 0, `beaker2` tag 1, `beaker3` tag 2(새로 인쇄),
각각 `/perception/object_pose/beaker{1,2,3}` — 두 비커 셀의 `pour_beakers.yaml`과 달리 beaker1도 자기 이름으로
나간다(그 표에서는 `held_beaker`). `measure_vessels.py`는 실제로 publish되는 쪽을 골라 읽는다. 태그 마운트와 크기는 두 비커 셀과 같다(70 mm, plate 110 mm).
