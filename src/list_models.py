from .utils import load_env, require
from .openai_helpers import make_client

def main():
    cfg = load_env()
    require(cfg["OPENAI_API_KEY"], "OPENAI_API_KEY")
    c = make_client(cfg["OPENAI_API_KEY"], cfg["OPENAI_API_BASE"])
    models = [m.id for m in c.models.list().data]
    print("\n".join(sorted(models)))

if __name__ == "__main__":
    main()