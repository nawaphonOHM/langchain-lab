import os


class DeepResearchMain:
    def __init__(self):
        self.max_concurrent_research_units = (
            os.getenv("MAX_CONCURRENT_RESEARCH_UNITS"))
        self.max_researcher_iterations = (
            os.getenv("MAX_RESEARCHER_ITERATIONS"))

    def run(self) -> None:
        pass
