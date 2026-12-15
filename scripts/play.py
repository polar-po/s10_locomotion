"""S10 정책의 기본 재생은 키보드이며 --auto로 공식 자동 명령 재생을 선택합니다."""

import sys


def main():
    args = sys.argv[1:]
    if "--auto" in args and "--keyboard" in args:
        raise SystemExit("--auto와 --keyboard는 함께 사용할 수 없습니다.")
    if "--auto" not in args:
        from s10_locomotion.playback import main as keyboard_main

        keyboard_main([arg for arg in args if arg != "--keyboard"])
    else:
        from isaaclab.cli import play

        import s10_locomotion.tasks  # noqa: F401
        from s10_locomotion.training import install_playback_runner

        install_playback_runner()
        sys.argv[:] = [sys.argv[0], *[arg for arg in args if arg != "--auto"]]
        play()


if __name__ == "__main__":
    main()
