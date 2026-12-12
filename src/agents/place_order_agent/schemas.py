from pydantic import BaseModel
from typing import Optional, Field

class ProductSolicitationSchema(BaseModel):
	description: str = Field(max_length=100, description="Description of the product requested")
	brands: Optional[list[str]]
	qty: Optional[int] = Field(None, gt=0, description="Quantity of the product requested")

class ProductsSolicitationListSchema(BaseModel):
	products: list[ProductSolicitationSchema] = Field(description="List of products solicitations extracted from the email")