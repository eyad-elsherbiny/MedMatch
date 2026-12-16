"""Terminal demo using the same workflow and catalog as the website."""
import argparse

from dotenv import load_dotenv

from catalog import MedicineCatalog
from workflow import FOCUSES, build_workflow


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="Compare Egyptian medicine label records.")
    parser.add_argument("name", nargs="?", help="Drug name in English or Arabic")
    parser.add_argument("--explain", choices=FOCUSES)
    args = parser.parse_args()

    catalog = MedicineCatalog()
    search = args.name if args.name is not None else input("Medicine name: ")
    candidates = catalog.find(search)
    if not candidates:
        print("No catalog records found. Check the brand, strength and dosage form.")
        return
    if len(candidates) == 1:
        selected = candidates[0]
    else:
        for index, product in enumerate(candidates, start=1):
            print(f"{index}. {product.name} · {product.form} · {product.route}")
        try:
            choice = int(input("Choose the number on your package: "))
        except (ValueError, EOFError):
            print("Enter a number from the list.")
            return
        if not 1 <= choice <= len(candidates):
            print("Enter a number from the list.")
            return
        selected = candidates[choice - 1]

    result = build_workflow(catalog).invoke({"product_id": selected.id, "focus": args.explain})
    print(f"\n{selected.name} · {selected.form} · {selected.route}")
    print("Composition:", ", ".join(f"{name} {value}" for name, value in selected.ingredients.items()))
    print("Source:", selected.source)
    print("\nMatching label records:")
    for medicine in result["matches"]:
        print(f"- {medicine.name} ({medicine.source})")
    if not result["matches"]:
        print("None in this sample.")
    if result.get("explanation"):
        print(f"\nExplanation ({result['explanation_mode']}):")
        for _, sentence in result["explanation"]:
            print("-", sentence)
    print("\nEducational comparison. Ask a pharmacist before switching medicines.")


if __name__ == "__main__":
    main()
