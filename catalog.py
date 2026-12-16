"""Read verified label fields and compare products with plain Python."""
import json
import re
import unicodedata
from pathlib import Path

from langchain_core.documents import Document

CATALOG_PATH = Path(__file__).parent / "data" / "medicines.json"
EDA_LIST = "https://edaegypt.gov.eg/media/pdzgaksr/otc-list-11-3-2026.pdf"
INGREDIENTS = {
    "paracetamol": ("باراسيتامول", "أسيتامينوفين", "acetaminophen"),
    "ibuprofen": ("إيبوبروفين", "ايبوبروفن"),
    "caffeine": ("كافيين", "الكافيين"),
}
FORMS = {
    "tablet": "أقراص",
    "film-coated tablet": "أقراص مغلفة بفيلم",
    "sugar-coated tablet": "أقراص مغلفة بالسكر",
    "suspension": "معلّق",
    "suppository": "لبوس",
    "soft capsule": "كبسولات جيلاتينية رخوة",
}
ROUTES = {"oral": "عن طريق الفم", "rectal": "عن طريق المستقيم"}
DIGITS_AND_LETTERS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹أإآٱى", "01234567890123456789ااااي"
)


def normalize(text):
    """Make Arabic and Latin catalog names easier to look up."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.translate(DIGITS_AND_LETTERS).replace("ـ", "")
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = re.sub(r"(?<=\d)(?=[a-z\u0621-\u064a])", " ", text)
    text = re.sub(r"(?<=[a-z\u0621-\u064a])(?=\d)", " ", text)
    text = re.sub(r"\bمجم\b", "mg", text)
    text = re.sub(r"\bمل\b", "ml", text)
    return " ".join(re.findall(r"[^\W_]+", text))


class Medicine:
    def __init__(self, row):
        self.id = row["id"]
        self.name = row["name"]
        self.arabic = row["arabic"]
        self.aliases = {normalize(name) for name in [self.name, self.arabic, *row["aliases"]]}
        self.ingredients = row["ingredients"]
        self.form = row["form"]
        self.route = row["route"]
        self.page = row["page"]
        self.note = row.get("note")
        self.leaflet = row.get("leaflet")

    @property
    def composition(self):
        return [(INGREDIENTS[name][0], strength) for name, strength in self.ingredients.items()]

    @property
    def form_label(self):
        return FORMS[self.form]

    @property
    def route_label(self):
        return ROUTES[self.route]

    @property
    def source(self):
        return f"{EDA_LIST}#page={self.page}"

    @property
    def ingredient_text(self):
        return "، ".join(name for name, _ in self.composition)

    def differences(self, other):
        differences = []
        if self.ingredients.keys() != other.ingredients.keys():
            differences.append("المواد الفعّالة")
        elif self.ingredients != other.ingredients:
            differences.append("التركيز")
        if self.form != other.form:
            differences.append("الشكل الدوائي")
        if self.route != other.route:
            differences.append("طريقة الاستخدام")
        return differences

    def to_document(self):
        strength = ", ".join(f"{name} {value}" for name, value in self.ingredients.items())
        return Document(
            page_content=f"{self.name}. Active ingredients and strengths: {strength}. "
                         f"Dosage form: {self.form}. Route: {self.route}.",
            metadata={"id": self.id, "source": self.source, "page": self.page},
        )

    def __str__(self):
        return self.name


class MedicineCatalog:
    def __init__(self, path=CATALOG_PATH):
        with path.open(encoding="utf-8") as file:
            rows = json.load(file)
        self.products = {row["id"]: Medicine(row) for row in rows}
        if len(self.products) != len(rows):
            raise ValueError("Duplicate catalog product ID")

    def find(self, user_input):
        query = normalize(user_input)
        if not query:
            return []
        substance = next(
            (name for name, aliases in INGREDIENTS.items()
             if query in {normalize(alias) for alias in (name, *aliases)}),
            None,
        )
        if substance:
            return [product for product in self.products.values() if substance in product.ingredients]
        return [
            product for product in self.products.values()
            if any(alias == query or alias.startswith(query + " ") for alias in product.aliases)
        ]

    def retrieve(self, product_id):
        reference = self.products[product_id]
        matches = []
        excluded = []
        for product in self.products.values():
            if product.id == product_id or not reference.ingredients.keys() & product.ingredients.keys():
                continue
            differences = reference.differences(product)
            if differences:
                excluded.append((product, differences))
            else:
                matches.append(product)
        excluded.sort(key=lambda item: len(item[1]))
        return {
            "reference": reference,
            "matches": matches,
            "excluded": excluded,
            "documents": [product.to_document() for product in [reference, *matches]],
        }
