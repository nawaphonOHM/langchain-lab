from langchain_cli.langchain_cli_application import main


def test_main_prints_greeting(capsys):
    main()

    captured = capsys.readouterr()
    assert captured.out == "Hello World!\n"
