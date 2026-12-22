import deep_research
import dotenv


def main() -> None:
    print("load .env...")
    dotenv.load_dotenv()
    print("load .env...Done")
    deep_research.DeepResearchMain().run()
