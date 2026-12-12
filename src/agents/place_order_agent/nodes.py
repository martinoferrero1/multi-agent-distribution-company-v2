from agents.place_order_agent.schemas import ProductsSolicitationListSchema
from state import PlaceOrderState
from utils.chains_generator import get_raw_extraction_chain

class PlaceOrderAgent:

	def extract_raw_specified_products(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Extrae productos especificados en un texto no estructurado utilizando un LLM.
		La respuesta es estructurada según una clase Pydantic. La estructura incluye
		la descripción del producto, marcas posibles (si es None se acepta cualquier marca) y cantidad.
		"""
		specifications_text = state['specifications_email']

		chain = get_raw_extraction_chain(state['settings'], specifications_text)
		result: ProductsSolicitationListSchema = chain.invoke()

		state["raw_specifications_extracted"] = result

		return state

	def ask_for_new_specifications_email(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Solicita al cliente que reenvíe las especificaciones del producto si no se pudieron detectar inicialmente.
		"""
		if state['first_answer']:
			msg = GREETING_MSG + RETRY_SPECIFICATIONS_EMAIL
			state['first_answer'] = False
		else:
			msg = RETRY_SPECIFICATIONS_EMAIL

		answer: str = wait_for_confirmation(msg, type="request_retry_specifications_email", recipient="customer")

		state['specifications_email'] = answer

		return state

	def compare_specifications_with_catalog(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Compara las especificaciones extraídas (descripción contra nombre + descripción y marca contra marca)
		con el catálogo de productos utilizando similitud semántica basada en embeddings.
		"""
		specifications_extracted = state["raw_specifications_extracted"]

		catalog_prod_categories = session.execute(select(ProductCategory.name, ProductCategory.description)).fetchall()
		catalog_brands = session.execute(select(Brand.name)).fetchall()

		catalog_prod_categories_texts = [f"{p.name}: {p.description}" for p in catalog_prod_categories]
		catalog_prod_categories_embs = embedder.embed_documents(catalog_prod_categories_texts)
		catalog_brands_embs = embedder.embed_documents([b.name for b in catalog_brands])

		desc_comparisons, brands_comparisons = [], []
		desc_most_similar_options, brands_most_similar_options = {}, {}
		for spec in specifications_extracted.products:
			desc_extracted = getattr(spec, "description", None) or None
			if desc_extracted:
				if desc_extracted not in desc_most_similar_options:
					try: # en caso de que tanto el nombre como la descripcion del producto ya esten en el catalogo, no hace falta buscar similitudes
						if ": " in desc_extracted: # generalmente cuando pasa esto es por el resultado de una extracción previa ya formalizada, es raro que el LLM lo pueda extraer perfecto del usuario.
							# y no extraigo el nombre y la descripcion por separado porque el LLM suele confundirse mucho y poner cosas en uno que van en el otro o ambos y mezcla mucho, no es robusto
							# (a veces es muy fino diferenciar entre nombre y descripcion)
							index_in_catalog = catalog_prod_categories_texts.index(desc_extracted)
							name = catalog_prod_categories[index_in_catalog].name
							description = catalog_prod_categories[index_in_catalog].description
							existent_val = [{
								"name": name,
								"description": description,
								"similarity": 1.0
							}]
							desc_most_similar_options[desc_extracted] = existent_val
							desc_comparisons.append(existent_val)
						else:
							raise ValueError
					except ValueError:
						most_similar_descriptions = get_similarities(catalog_prod_categories, catalog_prod_categories_embs, desc_extracted, embedder, similarity_threshold=0.6, is_description=True)
						desc_most_similar_options[desc_extracted] = most_similar_descriptions
						desc_comparisons.append(most_similar_descriptions)
				else:
					desc_comparisons.append(desc_most_similar_options[desc_extracted])
			else:
				desc_comparisons.append(None)

			brands_extracted = getattr(spec, "brands", None) or None
			if brands_extracted:
				brand_matches = []
				for brand_ext in brands_extracted: # ya que puede haber varias marcas opcionales extraidas en una especificacion en concreto
					if brand_ext not in brands_most_similar_options:
						if brand_ext in catalog_brands:
							existent_val = [{
								"name": brand_ext,
								"similarity": 1.0
							}]
							brands_most_similar_options[brand_ext] = existent_val
							brand_option_matches = existent_val
						else:
							most_similar_brands = get_similarities(catalog_brands, catalog_brands_embs, brand_ext, embedder, similarity_threshold=0.45, is_description=False) # para las marcas la similitud es mucho mas permisiva porque es mas complicado encontrar similitud semantica que con las descripciones
							brands_most_similar_options[brand_ext] = most_similar_brands
							brand_option_matches = most_similar_brands
					else:
						brand_option_matches = brands_most_similar_options[brand_ext]
					brand_matches.append(brand_option_matches)
				brands_comparisons.append(brand_matches)
			else:
				brands_comparisons.append(None)

		state["semantic_matches"] = {
			"products": desc_comparisons,
			"brands": brands_comparisons
		}

		return state

	def select_final_solicitations(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Selecciona las mejores opciones de productos y marcas basándose en las comparaciones semánticas realizadas previamente.
		"""
		raw_specs = state["raw_specifications_extracted"].products
		semantic_comparison = state["semantic_matches"]

		products_sim = semantic_comparison["products"]
		brands_sim = semantic_comparison["brands"]

		results = []
		products_final_decisions = {}
		brands_final_decisions = {}

		for i in range(len(raw_specs)):
			spec = raw_specs[i]
			spec_description = spec.description
			spec_brands = spec.brands
			qty = spec.qty

			prod_candidates = products_sim[i]

			if not spec_description or spec_description.strip() == "":
				product_result = None
			elif spec_description in products_final_decisions:
				product_result = products_final_decisions[spec_description]
			else:
				name_result, desc_result = choose_best_option(prod_candidates, spec_description, is_description=True)
				product_result = {
					"name": name_result,
					"description": desc_result
				}
				products_final_decisions[spec_description] = product_result

			if not spec_brands or len(spec_brands) == 0:
				brands_result = None
			else:
				brands_result = []
				brand_candidates = brands_sim[i]
				for j, spec_brand_option in enumerate(spec_brands):
					if spec_brand_option in brands_final_decisions:
						brand_result = brands_final_decisions[spec_brand_option]
						brands_result.append(brand_result)
					else:
						brand_candidates = brand_candidates[j] if j < len(brand_candidates) else [] # no deberia pasar pero por si llegara a haber mas especificaciones de marcas que comparaciones candidatas
						name_brand_result, _ = choose_best_option(brand_candidates, spec_brand_option, is_description=False)
						brands_result.append(name_brand_result)
						brands_final_decisions[spec_brand_option] = name_brand_result

			results.append({
				"product": product_result,
				"brands": brands_result,
				"qty": qty
			})

		state["options_choosen"] = group_equal_solicitations(results)

		return state

	def generate_request_retry_solicitations_msg(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Genera un mensaje para el cliente solicitando que reintente enviar las especificaciones de productos y marcas.
		"""
		message_for_customer = get_retry_msg(state["solicitations_detected_message"]["msg"], is_solicitations_msg=True)

		state["solicitations_detected_message"]["msg"] = message_for_customer

		return state

	def generate_solicitations_detected_message(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Genera un mensaje para el cliente basado en las solicitudes de productos extraídas y seleccionadas.
		"""
		extracted = state["options_choosen"]

		lines = []
		valid_solicitations_found = False

		if state.get("first_answer", True): # si es la primera respuesta al cliente, se agrega el mensaje de saludo y el de solicitud inicial (no resultante de cambios)
			lines.append(GREETING_MSG)
			state["first_answer"] = False
			lines.append(ORIGINAL_SOLICITATION_MSG)
		elif state.get("solicitations_detected_message"): # si ya habia un mensaje respondiendo a solicitudes, se envia el mensaje de especificaciones detectadas pos cambios
			lines.append(SOLICITATIONS_MODIFIED_MSG)
		else:
			lines.append(ORIGINAL_SOLICITATION_MSG) # si no es el primer mensaje del sistema al cliente, pero es el primero de solicitudes, se envia el de solicitud inicial

		info_solicitations_msg, valid_solicitations_found = get_info_msg_from_solicitations(extracted)

		lines.append(info_solicitations_msg)

		if valid_solicitations_found:
			lines.append(CONFIRMATION_MSG)
		else:
			lines.append("⚠ Sorry, as you can see we could not identify any valid product solicitations from your request.\n")
			lines.append("If you agree to cancel the order, please confirm. Otherwise, you can modify your request to try with different products or brands.")

		lines.append(CONTACT_SUPPORT_MSG)

		state["solicitations_detected_message"] = {
			"msg": "\n".join(lines),
			"accept_to_cancel": not valid_solicitations_found
		}

		return state

	def ask_options_choosen_confirmation(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Solicita la confirmación del cliente sobre las opciones de productos y marcas seleccionadas.
		"""
		msg_type = "request_options_choosen_confirmation"
		message_for_customer = state["solicitations_detected_message"]["msg"]

		state["customer_conf"] = wait_for_confirmation(message_for_customer, msg_type)

		return state

	def process_customer_conf_options_choosen(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Procesa la confirmación del cliente sobre las opciones de productos y marcas seleccionadas,
		clasificando su intención en "accept", "cancel", "modify" o "retry".
		"""
		customer_message = state["customer_conf"]

		result = get_intent_from_customer_confirmation(customer_message, accept_to_cancel=state["solicitations_detected_message"]["accept_to_cancel"])

		if result == "retry":
			state["customer_conf"] = None

		state["customer_conf_intent"] = result

		return state

	def process_modifications(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Aplica las modificaciones solicitadas por el cliente a las opciones de productos y marcas seleccionadas.
		"""
		previous_solicitations = convert_detected_solicitations_into_raw_format(state["options_choosen"])
		customer_modifications = state["customer_conf"]

		# demasiado detallado ya de por si para few-shot (seria demasiada info de entrada y sobre todo para los modelos que estoy usando), y para one-shot es mucho, ademas ya esta bastante detallado para evitar ambiguedades. Por eso en este caso lo hago one-shot
		system_prompt = """
	You are a transformation engine.
	Your task is to APPLY modifications to an existing list of structured product solicitations.
	You have to apply the additions, removals and updates requested in the customer message.
	Each product in the output (specifically within "products" list) MUST follow this schema:

	description: A comprehensive summary that includes the explicit product name mentioned by the user, plus any key characteristics or specifications (e.g., size, length, material, type, condition). This field must contain ALL information required to identify the part, except for brand and quantity.
	brands: A LIST of explicit brand options mentioned. If only one brand is mentioned, it should still be returned as a list (e.g., ["Mahle"]). If no brand options are mentioned, return null.
	qty: the explicit quantity if mentioned; otherwise null.

	DO NOT include explanations or reasoning, just return the specifications in the required format.

	You will receive:
	1. A list named `previous_solicitations` containing structured product entries.
		Each entry has the schema:
		{
			"description": string,
			"brands": list[string] OR null,
			"qty": integer OR null
		}

	2. A text message (`customer_modification_text`) where the user indicates changes.

	You have to follow these rules EXACTLY to apply the modifications:

	-----------------------
	### GENERAL RULES
	-----------------------
	1. **NEVER invent a product, brand, or quantity** unless the user explicitly indicates it OR adds a new product.
	2. You MAY add a new product only if the user explicitly asks to add something new.
	3. If removing a product: completely remove that entry. Do NOT leave a placeholder.
	4. If removing all brands from a product: set `brands` to null, NEVER an empty list.
	5. Everything must remain within the same schema. Do not add new fields.

	-----------------------
	### IDENTIFYING REFERENCED PRODUCTS
	-----------------------
	A modification refers to an existing product if:
	- The user describes it in a way that clearly matches the `description` field.
	- Partial matches are allowed (e.g. "the brake pads" can match "brake pads of semimetallic material").
	- Brand references can help identify the product but SHOULD NOT be required.

	If the model is NOT sure which product the user refers to, it must NOT create a new product unless the user explicitly indicates adding a new item.

	-----------------------
	### BRAND RULES
	-----------------------
	For an existing product:
	- User may **add** brands → append them to the list.
	- User may **remove** brands → remove those brands.
	- If all brands are removed → `"brands": null`
	- User may **replace** brands (e.g. “change the ACDelco ones for Bosch”)
		→ interpret as “this becomes a separate product entry”.

	-----------------------
	### WHEN TO CREATE A SEPARATE ENTRY (IMPORTANT)
	-----------------------
	If the user refers to the SAME product description but:
	- Wants a different quantity independent from the existing one, OR
	- Wants a different set of brands (not additions/removals, but a separate restriction), OR
	- Says “I also want …” or “besides that I need…” → create a NEW entry.

	-----------------------
	### QUANTITY RULES
	-----------------------
	1. If the user gives a NEW explicit quantity → replace qty.
	2. If qty was null and the user gives a quantity → set the new qty.
	3. If the user says relative quantities:
		- "5 more", "3 extra", "add 2 more":
			→ add to existing quantity.
		- If existing qty is null → assume previous implicit quantity = 1, then add to it.

		Example:
		previous qty = null
		user says "I want 5 more"
		→ result qty = 1 (assumed default) + 5 = 6

	4. NEVER infer quantities unless explicitly stated by the user.

	-----------------------
	### DESCRIPTION RULES
	-----------------------
	User may:
	- Modify descriptions (“change the semimetallic pads to ceramic ones”).
	- Replace a description entirely.
	- Add a new description (new product).

	If a description is removed: remove the entire product.
	"""

		user_prompt = f"""
	Here are the current product solicitations:

	{previous_solicitations}

	The user has requested the following changes:

	"{customer_modifications}"

	Apply the modifications exactly following the system rules and return the output in the required format.
	"""

		try:
			result: ProductsSolicitationListSchema = products_solicitation_llm.invoke(
				[
					{"role": "system", "content": system_prompt},
					{"role": "user", "content": user_prompt}
				]
			)
		except Exception as e:
			raise RuntimeError(f"El flujo se detuvo por el siguiente error interno del modelo LLM mientras procesaba modificaciones sobre una orden: {e}")

		state["raw_specifications_extracted"] = result

		#print("Modificaciones aplicadas:")
		#print(result.products)

		return state

	def update_options_choosen_after_accept(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Actualiza las opciones de productos y marcas seleccionadas después de que el cliente las haya aceptado (por ejemplo si acepta seguir sin ciertos productos
		o marcas que no se pudieron identificar correctamente, o con una cantidad asumida).
		"""
		options_choosen = state["options_choosen"]

		updated_options = {}

		for (product_name, brand_tuple), info in options_choosen.items():
			if product_name.startswith(NO_SIMILAR_FOUND): # si no se habia encontrado ninguna categoria similar al producto, en el mensaje se indica que si se continua sin modificaciones en el pedido, se lo descarta
				continue

			if brand_tuple is not None:
				new_entry_brands = []
				for b in brand_tuple:
					if b.startswith(NO_SIMILAR_FOUND): # se descartan las marcas que no se pudieron identificar
						continue
					new_entry_brands.append(b)
				if len(new_entry_brands) == 0:
					new_entry_brands = None
				else:
					new_entry_brands = tuple(new_entry_brands)
			else:
				new_entry_brands = None

			qty = info["qty"]
			if qty is None:
				qty = 1
			else:
				qty = int(qty)

			updated_options[(product_name, new_entry_brands)] = {
				"description": info["description"],
				"qty": qty,
				"received": info["received"],
				"all_qty_specified": True # ya no importa, si se acepta es porque se entiende que la cantidad es la deseada (en las siguientes pasadas no se aclara que para ese producto parecio no especificarse bien la cantidad)
			}

		state["options_choosen"] = updated_options

		return state

	def get_supplier_solicitations(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Genera las solicitudes de productos a proveedores basándose en las opciones de productos y marcas seleccionadas,
		considerando la lógica de ranking:
		1. Prioriza inventario interno sobre externo.
		2. Dentro de cada tipo (interno/externo), prioriza las combinaciones producto-marca con menor precio de venta al cliente (para que el cliente compre más barato).
		3. Dentro de cada combinación producto-marca, prioriza los inventarios con menor precio de compra (para minimizar costos).
		"""
		requirements = state["options_choosen"]
		result: dict = {
			"details_by_product": {},
			"order_sell_price": 0.0,
		}

		for (category_name, allowed_brands_tuple), entry in requirements.items():
			if category_name is None or category_name.startswith(NO_SIMILAR_FOUND) or entry.get("received"):
				# aca hay una consideracion para el "received", cuando ocurre que por ejemplo se piden 5 unidades y los productos de uno de los proveedores (supongamos 3 unidades),
				# este va a contener False, pero a la par el numero de requeridos ya va a estar actualizado a 2 por otro nodo del flujo (igual en esta versión no se usa el campo "received"
				# porque se asume que una vez que llegan los productos llegan todos y no se vuelve para atrás, pero queda para después)
				continue

			qty_needed = entry.get("qty", None)
			if qty_needed is not None:
				qty_needed = int(qty_needed)
			else:
				qty_needed = 1
			if qty_needed <= 0: # no deberia pasar que sea menor o igual a 0, pero esta el chequeo igual
				continue

			abt_with_valid_brands = tuple(brand for brand in set(allowed_brands_tuple) if not brand.startswith(NO_SIMILAR_FOUND)) if allowed_brands_tuple is not None else None
			# ademas de no considerar las que no son marcas validas, con el set me aseguro de no tener marcas repetidas en la tupla, cosa que de por si no deberia pasar
			if abt_with_valid_brands is not None and len(abt_with_valid_brands) == 0:
				abt_with_valid_brands = None

			tuple_key = (category_name, abt_with_valid_brands)
			product_sol = {
				"missing": qty_needed,
				"total_sell_price": 0.0,
				"details_by_supplier": {}
			}

			category_obj = session.query(ProductCategory).filter_by(name=category_name).one_or_none()
			if category_obj is None: # tampoco deberia pasar, pero esta el chequeo por las dudas
				continue

			product_catalogs = category_obj.catalog

			if abt_with_valid_brands is not None:
				pc_filtered_by_brands = []
				for pc in product_catalogs:
					brand_object = pc.brand
					if brand_object is not None and brand_object.name is not None: # no deberia pasar pero por las dudas
						if brand_object.name in abt_with_valid_brands:
							pc_filtered_by_brands.append(pc)
				product_catalogs = pc_filtered_by_brands # ya deberia contener solo productos asociados a las marcas permitidas en la solicitud

			if not product_catalogs:
				result["details_by_product"][tuple_key] = product_sol # si no se pudo encontrar ningun producto de esa categoria asociado a una marca permitida, se devuelve el resultado con todos los missing
				continue

			for phase_internal in (True, False):
				if product_sol["missing"] <= 0: # ya se cubrieron todas las unidades necesarias, este primer chequeo evita el sorted y procesamiento inncesesario
					break
				product_catalogs_sorted = sorted(product_catalogs, key=lambda pc: float(pc.sell_price))
				for pc in product_catalogs_sorted:
					if product_sol["missing"] <= 0: # se vuelve a chequear nuevamente si se cubrieron todas las unidades necesarias, pero dentro del bucle de productos ordenados
						break

					invs = [inv for inv in pc.inventory if inv.stock > 0]
					if not invs: # si no hay inventario disponible para ese producto y marca, se sigue con las siguientes combinaciones de producto y marca que satisfagan la solicitud
						continue

					filtered_invs = []
					for inv in invs: # en este for se filtran los inventarios segun si son internos o no, dependiendo de la fase actual)
						supp = inv.supplier
						is_internal = (str(supp.id) == "INTERNAL")
						if phase_internal and is_internal:
							filtered_invs.append((inv, supp))
						if (not phase_internal) and (not is_internal):
							filtered_invs.append((inv, supp))

					if not filtered_invs: # no hay inventario interno disponible en la fase interna, o externo disponible en la fase externa, para una combinacion de producto y marca
						continue

					filtered_invs.sort(key=lambda tup: float(tup[0].price)) # ordeno los inventarios filtrados por precio de compra (mas barato primero)

					for inv, supp in filtered_invs:
						if product_sol["missing"] <= 0: # nuevamente se hace el chequeo pero dentro del bucle de inventarios filtrados para la fase interna o externa
							break
						available = int(inv.stock)
						if available <= 0:
							continue
						take = min(available, product_sol["missing"])
						brand_obj = pc.brand
						brand_name = brand_obj.name

						add_supplier_solicitation(
							supplier_id=str(supp.id),
							brand_name=str(brand_name),
							take_qty=take,
							sell_price=float(pc.sell_price),
							buy_price=float(inv.price),
							product_sol=product_sol
						)

			result["details_by_product"][tuple_key] = product_sol
			result["order_sell_price"] += product_sol["total_sell_price"]

		state["supplier_solicitations"] = result

		#print("Solicitudes a proveedores generadas:")
		#print(result)

		return state

	def generate_found_products_message(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Genera un mensaje para el cliente basado en la disponibilidad de productos encontrada en el inventario.
		"""
		total_amount = state["supplier_solicitations"]["order_sell_price"]
		results = state["supplier_solicitations"]["details_by_product"]
		lines = []

		if state.get("found_products_message"):
			lines.append(SOLICITATIONS_MODIFIED_AFTER_PRODUCTS_FOUND_MSG)
		else:
			lines.append(ORIGINAL_PRODUCTS_FOUND_MSG)

		for (product_name, brand_tuple), info in results.items():
			missing = info.get("missing", 0)
			total_sell_price = info.get("total_sell_price", 0.0)
			details_by_supplier = info.get("details_by_supplier", {})

			lines.append(f"### • Product: {product_name}")

			brand_summary = {}

			for supplier_data in details_by_supplier.values():
				details_by_brand = supplier_data.get("details_by_brand", {})

				for brand, brand_info in details_by_brand.items():
					qty = brand_info["qty"]
					unit_price = brand_info["sell_price"]

					if brand not in brand_summary:
						brand_summary[brand] = {"qty": qty, "unit_price": unit_price}
					else:
						brand_summary[brand]["qty"] += qty

			if not brand_summary:
				if brand_tuple is not None:
					lines.append(f"❗ We could not obtain stock for any of the accepted brands ({', '.join(brand_tuple)}).")
				else:
					lines.append("❗ We could not obtain stock for this product among any of the brands we are currently working with.") # caso de cuando no se especifico marcas en si pero igual no se encontro para ninguna de todas las posibles
				if missing > 0:
					lines.append(f"Requested quantities: **{missing} missing**.")
				lines.append("This product cannot be fulfilled unless you adjust your request, but if not it will be excluded from the order.\n")
				continue

			for brand, binfo in brand_summary.items():
				qty = binfo["qty"]
				unit_price = binfo["unit_price"]
				subtotal = qty * unit_price

				lines.append(f"- **{brand}** → Qty: **{qty}**, Unit price: **${unit_price}**, Subtotal: **${subtotal:.2f}**")

			lines.append(f"\n**Total price for this product:** **${total_sell_price:.2f}**")

			if missing > 0:
				lines.append(f"⚠ **Missing quantity:** {missing} units.")

			lines.append("")

		if total_amount > 0:
			stock_available_for_any_product = True
			lines.append(f"### **Total for all products:** **${total_amount:.2f}**\n")
			lines.append(CONFIRMATION_MSG)
		else:
			stock_available_for_any_product = False
			lines.append("⚠ Sorry, as you can see there is no stock available for any of the requested products with the specified brands in each case.")
			lines.append("If you agree to cancel the order, please confirm. Otherwise, you can modify your request to try with different products or brands.")

		lines.append("Please, if you want to make any changes, specify them clearly and based on the specification below,")
		lines.append("to avoid any misunderstandings between the availability we just mentioned and your actual request,")
		lines.append("so we will then attempt to repeat the specifications confirmation process.")

		lines.append("")

		lines.append(get_info_msg_from_solicitations(state["options_choosen"])[0]) # de esta forma si el cleinte quiere hacer cambios, se indica que se base en las especificaciones a partir de las cuales se hizo la busqueda de
		# stock, en vez de hacerlo en base al resultado de la busqueda de stock en si, que puede traer ambiguedades con la especificacion original
		# Por ejemplo si se encontraron solo 5 de 15 para un producto y quiere hacer cambios, los cambios se expresan en base a la especificacion en si, entonces si en realidad quiere 3 unidades no va a decir que para ese
		# quiere 2 menos, sino que prefiere 3, quiere 12 menos, o algo similar, pero lo importante es mantener la referencia a la solicitud en si

		lines.append(CONTACT_SUPPORT_MSG)

		state["found_products_message"] = {
			"msg": "\n".join(lines),
			"accept_to_cancel": not stock_available_for_any_product
		}

		return state

	def ask_found_products_confirmation(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Solicita la confirmación del cliente sobre los productos encontrados y su disponibilidad.
		"""
		msg_type = "request_found_products_confirmation"
		message_for_customer = state["found_products_message"]["msg"]

		state["customer_conf"] = wait_for_confirmation(message_for_customer, msg_type)

		return state

	def process_customer_conf_found_products(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Procesa la confirmación del cliente sobre los productos encontrados y su disponibilidad,
		clasificando su intención en "accept", "cancel", "modify" o "retry".
		"""
		customer_message = state["customer_conf"]

		result = get_intent_from_customer_confirmation(customer_message, accept_to_cancel=state["found_products_message"]["accept_to_cancel"])

		if result == "retry":
			state["customer_conf"] = None

		state["customer_conf_intent"] = result

		return state

	def generate_request_retry_found_products_msg(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Genera un mensaje para el cliente solicitando que reintente confirmar los productos encontrados.
		"""
		message_for_customer = get_retry_msg(state["found_products_message"]["msg"], is_solicitations_msg=False)

		state["found_products_message"]["msg"] = message_for_customer

		return state

	def requests_products_from_each_supplier(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Genera y envía las solicitudes de productos a cada proveedor basado en las solicitudes agregadas previamente.
		"""
		supplier_solicitations_products = state["supplier_solicitations"]["details_by_product"]

		orders_by_supplier = {}

		for (product_name, _), info in supplier_solicitations_products.items():
			details_by_supplier = info.get("details_by_supplier", {})

			for supplier_id, supplier_info in details_by_supplier.items():
				if supplier_id not in orders_by_supplier:
					orders_by_supplier[supplier_id] = {
						"total_order_price": supplier_info.get("total_buy_price"),
						"products": {}
					}
				else:
					orders_by_supplier[supplier_id]["total_order_price"] += supplier_info.get("total_buy_price")
				orders_by_supplier[supplier_id]["products"][product_name] = supplier_info["details_by_brand"]

		for sup_id, sup_sol_info in orders_by_supplier.items():
			order_msg, supplier_name, supplier_email = generate_supplier_order_msg(sup_id, sup_sol_info)
			#print(order_msg)
			if supplier_name != "Unknown Supplier":
				wait_for_confirmation(order_msg, f"order_products_of_{sup_id}_to_{supplier_email}", recipient=supplier_name) # aca dado que esta simplificado simulo solo que se mandan y cuando responden es que llego todo, pero en el medio habria que hacer validaciones respecto a cada solicitud

		return state

	def route_by_payment_situation(state: PlaceOrderState) -> Literal["payment_completed", "payment_incomplete", "payment_failed"]:
		"""
		Determina la ruta a seguir basada en el estado del pago.
		"""
		payment_status = state.get("payment_status")
		total_order_price = state["supplier_solicitations"]["order_sell_price"]

		#print("Current payment status:", payment_status)
		if payment_status.get("cancel", False): # aunque es un caso muy raro, si se detectara una cancelacion a la vez que se completa el pago, se da prioridad a la cancelacion y se retorna el dinero
			return "payment_failed"
		elif payment_status["amount_paid"] >= total_order_price:
			return "payment_completed"
		elif payment_status["attempts"] > MAX_PAYMENT_ATTEMPTS: # si se supera la cantidad pero en ese momento se completa el pago, se acepta igual (por eso no hago un OR con el primero, par chequear lo otro primero)
			return "payment_failed"
		else:
			return "payment_incomplete"

	def ask_for_payment(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Solicita el pago al cliente basado en el estado actual del pago.
		"""
		payment_status = state.get("payment_status", None)
		total_remaining = state["supplier_solicitations"]["order_sell_price"] - payment_status.get("amount_paid", 0.0) if payment_status else state["supplier_solicitations"]["order_sell_price"]

		if not payment_status:
			starting_msg = f"""
		Good news, we have successfully received all the requested products!
		The total amount for your order is: **${total_remaining:.2f}**.
		"""
		else:
			last_payment = payment_status.get("last_payment_amount", 0.0)
			if last_payment and last_payment > 0:
				starting_msg = f"""
		Sorry, it seems that the last payment of **${last_payment:.2f}** was not sufficient to cover the total amount.
		The remaining amount to be paid is: **${total_remaining:.2f}**.
		"""
			else:
				starting_msg = f"""
		Sorry, it seems that last payment attempt was not successful due to some issue.
		The total amount to be paid is: **${total_remaining:.2f}**.
		"""

		complete_msg = f"""
		{starting_msg}
		Please proceed with the payment at your earliest convenience, our payment methods are as follows:

		- Credit/Debit Card
		- Bank Transfer (if you choose this method, please send us the payment confirmation to our support email)
		- PayPal

		If you have any questions or need assistance with the payment process, feel free to contact our support team.
		Thank you for choosing our services!
		"""

		payment_info = wait_for_confirmation(complete_msg, "request_payment_confirmation", recipient="Customer") # aca simulo que la respuesta del cliente la recibe por fuera un sistema de cobros y la respuesta es la confirmacion de si se realizo el pago correctamente o no

		total_paid = payment_info.get("amount", 0.0)
		cancelation = payment_info.get("cancel", False)

		try:
			total_paid = max(float(total_paid), 0.0)
		except Exception:
			total_paid = 0.0

		if not payment_status:
			payment_status = {
				"amount_paid": total_paid,
				"last_payment_amount": total_paid,
				"attempts": 1,
				"cancel": cancelation
			}
		else:
			payment_status["amount_paid"] += total_paid
			payment_status["last_payment_amount"] = total_paid
			payment_status["attempts"] += 1
			payment_status["cancel"] = cancelation

		state["payment_status"] = payment_status

		return state

	def update_products_stock_on_completion(state: PlaceOrderState) -> PlaceOrderState: # para simplificar no hago chequeos porque se supone que si se llego a este nodo, el stock estaba disponible y las claves son validas
		"""
		Actualiza el stock de los productos en el inventario después de que se haya completado el pago.
		"""
		final_solicitations = state["supplier_solicitations"]["details_by_product"]
		for (product_category_name, _), info in final_solicitations.items():
			details_by_supplier = info.get("details_by_supplier", {})

			for supplier_id, supplier_info in details_by_supplier.items():
				details_by_brand = supplier_info.get("details_by_brand", {})

				for brand_name, brand_info in details_by_brand.items():
					qty = brand_info["qty"]

					category = session.query(ProductCategory).filter_by(
						name=product_category_name
					).first()

					brand = session.query(Brand).filter_by(
						name=brand_name
					).first()

					product = session.query(ProductCatalog).filter_by(
						category_id=category.id,
						brand_id=brand.id
					).first()

					inventory = session.query(Inventory).filter_by(
						product_id=product.id,
						supplier_id=supplier_id
					).first()

					inventory.stock -= qty
					#print(f"Updated stock for product '{product_category_name}' (Brand: '{brand_name}') from supplier '{supplier_id}': New stock is {inventory.stock} units.")

		session.commit()
		#print("(All product stocks have been successfully updated)")

		return state

	def schedule_delivery_date_and_products_details(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Programa la fecha estimada de entrega y los detalles de los productos en el sistema de seguimiento.
		"""
		print("\n")
		print("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
		print("(Simulating scheduling delivery date and product details in the tracking system)")
		print(MESSAGE_FROM_AGENT)
		print("Scheduling delivery date and product details in the tracking system...") # esto lo hago asi para no complicar tanto el flujo

		state["estimated_delivery_dates"] = {
			"earliest": datetime.now() + timedelta(days=EARLIEST_DELIVERY_DAYS),
			"latest": datetime.now() + timedelta(days=LATEST_DELIVERY_DAYS)
		}

		return state

	def send_completion_msg(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Envía un mensaje de confirmación de finalización de compra al cliente.
		"""
		earliest_day = state["estimated_delivery_dates"]["earliest"]
		latest_day = state["estimated_delivery_dates"]["latest"]
		only_date_format = "%d-%m-%Y"
		msg = f"""
	Congratulations! We have received your payment successfully.
	Your order is now fully processed and will be prepared for shipment.
	You can pick up your order at the designated pickup location in your city (detailed in our tracking system).
	Although you can follow the status of your order through our tracking system, the estimated delivery time is approximately 3 to 5 days (between {earliest_day.strftime(only_date_format)} and {latest_day.strftime(only_date_format)}).
	Until next time, thank you for choosing our services!
	"""
		print("\n")
		print("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
		print("(Simulating sending completion message to the customer)")
		print(MESSAGE_FROM_AGENT)
		print(msg)

		return state

	def cancel_order(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Procesa la cancelación del pedido y envía un mensaje de confirmación al cliente.
		"""
		payment_status = state.get("payment_status")
		if not payment_status: # si la cancelacion se da antes de la fase de pago por decision del cliente
			msg = "The order has been canceled successfully. We hope to assist you again in the future."
		else:
			if payment_status.get("amount_paid", 0.0) > 0.0:
				refund_msg = f"A refund of **${payment_status['amount_paid']:.2f}** will be processed to your original payment method within 5-7 business days."
			else:
				refund_msg = ""
			if payment_status.get("cancel", False):
				msg = f"The order has been canceled successfully as per your request.{" " + refund_msg if refund_msg else ""} We hope to assist you again in the future."
			else:
				msg = f"The order has been canceled due to incomplete payment after multiple attempts.{" " + refund_msg if refund_msg else ""} We hope to assist you again in the future."

		print("\n")
		print("- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -")
		print("(Simulating sending order cancellation message to the customer)")
		print(MESSAGE_FROM_AGENT)
		print(msg)

	def update_product_stock_after_payment_cancellation(state: PlaceOrderState) -> PlaceOrderState:
		"""
		Actualiza el inventario de los productos que fueron solicitados a proveedores externos ante una
		cancelación a último momento cuando ya fueron comprados a los proveedores.

		Si ya existe una entrada INTERNAL para ese producto-marca:
			- Se incrementa el stock.
			- Se actualiza el price de compra al máximo entre:
				(precio interno actual, precio de compra al proveedor externo)

		Si no existe la entrada con proveedor INTERNAL para ese producto-marca en el inventario, se crea una nueva.
		"""
		final_solicitations = state["supplier_solicitations"]["details_by_product"]

		for (product_category_name, _), info in final_solicitations.items():
			details_by_supplier = info.get("details_by_supplier", {})

			for _, supplier_info in details_by_supplier.items():
				details_by_brand = supplier_info.get("details_by_brand", {})

				for brand_name, brand_info in details_by_brand.items():
					qty = brand_info["qty"]
					buy_price = brand_info["buy_price"]

					category = session.query(ProductCategory).filter_by(
						name=product_category_name
					).first()

					brand = session.query(Brand).filter_by(
						name=brand_name
					).first()

					product = session.query(ProductCatalog).filter_by(
						category_id=category.id,
						brand_id=brand.id
					).first()

					internal_inventory = session.query(Inventory).filter_by(
						product_id=product.id,
						supplier_id="INTERNAL"
					).first()

					if internal_inventory:
						internal_inventory.stock += qty
						internal_inventory.price = max(
							internal_inventory.price,
							buy_price
						)

					else:
						# No existe → crear entrada INTERNAL
						new_internal_entry = Inventory(
							product_id=product.id,
							supplier_id="INTERNAL",
							stock=qty,
							price=buy_price
						)
						session.add(new_internal_entry)

		session.commit()

		return state