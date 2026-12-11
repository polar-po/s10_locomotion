"""S10 정책을 자동 명령 또는 --keyboard 키보드 명령으로 재생합니다."""

import sys


def main():
    if "--keyboard" in sys.argv[1:]:
        from s10_locomotion.playback import main as keyboard_main

        argv = [arg for arg in sys.argv[1:] if arg != "--keyboard"]
        keyboard_main(argv)
    else:
        from isaaclab.cli import play

        import s10_locomotion.tasks  # noqa: F401
        from s10_locomotion.training import install_playback_runner

        install_playback_runner()
        play()


if __name__ == "__main__":
    main()
