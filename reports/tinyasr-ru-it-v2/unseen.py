#!/usr/bin/env python3
"""Additional fixed corpus for Tape's existing mixed-speech test. Synthetic Milena only."""
import argparse, csv, importlib.util, os, shutil, subprocess, sys
from pathlib import Path
from tempfile import TemporaryDirectory

CASES = (
    ("Проверь пожалуйста", "dashboard", "после запуска сервиса"),
    ("Мы перенесли", "deadline", "на следующую пятницу"),
    ("Нам нужно закончить", "sprint", "до конца недели"),
    ("Сотрудник оставил", "comment", "под новой задачей"),
    ("Надо добавить", "button", "в верхнюю часть экрана"),
    ("Я отправлю", "invoice", "сразу после встречи"),
    ("Для проверки используем", "sandbox", "с тестовыми данными"),
    ("Сначала обновите", "browser", "на рабочей станции"),
    ("Вчера мы исправили", "frontend", "для мобильной версии"),
    ("Мы обсуждали", "design system", "на утренней встрече"),
    ("Кто может проверить", "pipeline", "после завершения сборки"),
    ("Сохрани этот", "query", "в отдельный файл"),
    ("Сегодня нужно опубликовать", "release notes", "на сайте"),
    ("На следующем этапе меняем", "database", "для всего проекта"),
    ("После запуска отправим", "notification", "в общий канал"),
    ("Отправь пожалуйста", "screenshot", "на почту"),
    ("Вчера команда провела", "demo", "для наших клиентов"),
    ("Давайте проверим", "backup", "перед обновлением базы"),
    ("Я перенесу задачу в", "backlog", "до следующего месяца"),
    ("Для этой задачи нужен", "developer", "из соседней команды"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("mixed", root / "scripts/mixed-speech.py")
    mixed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mixed)
    cases = []
    for i, (pre, term, post) in enumerate(CASES):
        ref = f"{pre} {term} {post}"
        cases.append((i + 1, "latin", ref, [term], [("Milena", ref)], 0))
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        mixed.generate(work, cases)
        for file in ("speech.blood", "speech_tests.blood"):
            shutil.copyfile(root / file, work / file)
        (work / "package.blood").write_text('Package { name: "tape", toolchain: "0.0.29" }\n')
        out = csv.writer(sys.stdout, lineterminator="\n")
        out.writerow(["runtime", "case", "style", "reference", "terms", "plan", "ru", "auto",
                      "hits_ru", "hits_auto", "exact_ru", "exact_auto"])
        for label, runtime in (("Tape", args.baseline), ("test-1", args.candidate)):
            subprocess.run(["blood", "test", "--engine", "native", "--timeout", "120",
                            "-k", "mixed sentence comparison"], cwd=work, check=True,
                           stdout=sys.stderr, env=dict(os.environ, TAPE_MIXED_FIXTURES=tmp,
                                                      TAPE_SPEECH_DIR=str(runtime.resolve())))
            mixed.report(out, label, work, cases)


if __name__ == "__main__":
    main()
