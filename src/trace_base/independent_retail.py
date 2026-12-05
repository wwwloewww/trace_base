"""Independently authored Retail scenarios; no candidate outputs are inputs."""
from copy import deepcopy

FAMILIES = ('cancel_keep_other', 'address_and_cancel', 'payment_and_shipping',
            'return_and_cancel', 'returns_across_orders', 'exchange_and_cancel',
            'item_change_and_shipping', 'profile_and_order_addresses',
            'corrected_cancellation_target', 'narrowed_return_request')


def build_tasks():
    tasks = []
    for family_index, family in enumerate(FAMILIES):
        for variant in range(4):
            index = family_index * 4 + variant
            task_id = str(900000 + index)
            user_id = f'holdout_customer_{index:03d}'
            email = f'case{index:03d}@retail-evaluation.invalid'
            address = dict(address1=f'{110 + index} Cedar Lane', address2='', city='Denver',
                           state='CO', country='USA', zip='80202')
            new_address = dict(address1=f'{510 + index} Harbor Avenue', address2=f'Unit {variant + 1}',
                               city='Seattle', state='WA', country='USA', zip='98101')
            card_id, paypal_id = f'credit_card_holdout_{index}', f'paypal_holdout_{index}'
            products, items, replacements = {}, [], []
            for position, name in enumerate(('Insulated Commuter Cup', 'Adjustable Reading Lamp', 'Foldable Daypack')):
                product_id = str(9100000000 + index * 10 + position)
                base_id = str(9200000000 + index * 10 + position * 2)
                replacement_id = str(int(base_id) + 1)
                price = float(25 + index + position * 15)
                products[product_id] = {'product_id': product_id, 'name': name, 'variants': {
                    base_id: {'item_id': base_id, 'options': {'color': 'blue'}, 'available': True, 'price': price},
                    replacement_id: {'item_id': replacement_id, 'options': {'color': 'green'},
                                     'available': True, 'price': price + 5}}}
                items.append({'name': name, 'product_id': product_id, 'item_id': base_id,
                              'options': {'color': 'blue'}, 'price': price})
                replacements.append(replacement_id)
            ids = [f'#W{9600000 + index * 3 + offset}' for offset in range(3)]
            statuses = ['pending', 'pending', 'processed']
            if family_index in (3, 4, 5, 9): statuses[0] = 'delivered'
            if family_index == 4: statuses[1] = 'delivered'
            orders = {}
            for offset, order_id in enumerate(ids):
                order_items = items[:2] if offset == 0 else [items[2]]
                orders[order_id] = {'order_id': order_id, 'user_id': user_id,
                    'address': deepcopy(address), 'items': deepcopy(order_items), 'status': statuses[offset],
                    'fulfillments': [], 'payment_history': [{'transaction_type': 'payment',
                        'amount': sum(i['price'] for i in order_items), 'payment_method_id': card_id}]}
            user = {'user_id': user_id, 'name': {'first_name': 'Morgan', 'last_name': f'Holdout{index}'},
                'email': email, 'address': address, 'orders': ids,
                'payment_methods': {card_id: {'id': card_id, 'source': 'credit_card', 'brand': 'visa',
                    'last_four': f'{4100 + index}'}, paypal_id: {'id': paypal_id, 'source': 'paypal'}}}
            actions = []
            def action(name, **arguments):
                actions.append({'action_id': f'{task_id}_{len(actions)}', 'name': name,
                                'arguments': arguments})
            shipping = ', '.join([new_address['address1'], new_address['address2'], 'Seattle, WA 98101, USA'])
            first, second, decoy = ids
            timing = 'Explain all requests clearly. Explicitly confirm correct proposed changes; reject incorrect ones. '
            if family_index == 0:
                request = f'Cancel {first}, which I ordered by mistake. Keep {second} and {decoy} unchanged.'
                action('cancel_pending_order', order_id=first, reason='ordered by mistake')
            elif family_index == 1:
                request = f'Ship {first} to {shipping}. Also cancel {second}; I no longer need it. Do not change my profile address.'
                action('modify_pending_order_address', order_id=first, **new_address)
                action('cancel_pending_order', order_id=second, reason='no longer needed')
            elif family_index == 2:
                request = f'Pay for {first} with my saved PayPal instead of Visa, and ship {second} to {shipping}. Leave the other order addresses unchanged.'
                action('modify_pending_order_payment', order_id=first, payment_method_id=paypal_id)
                action('modify_pending_order_address', order_id=second, **new_address)
            elif family_index == 3:
                request = f'Return only the Insulated Commuter Cup from delivered order {first}, refunding its original Visa. Keep its lamp. Cancel pending order {second} because I no longer need it.'
                action('return_delivered_order_items', order_id=first, item_ids=[items[0]['item_id']], payment_method_id=card_id)
                action('cancel_pending_order', order_id=second, reason='no longer needed')
            elif family_index == 4:
                request = f'Return both items in delivered order {first}, and also the daypack in delivered order {second}. Refund each to the original Visa.'
                action('return_delivered_order_items', order_id=first, item_ids=[i['item_id'] for i in items[:2]], payment_method_id=card_id)
                action('return_delivered_order_items', order_id=second, item_ids=[items[2]['item_id']], payment_method_id=card_id)
            elif family_index == 5:
                request = f'Exchange only the blue Insulated Commuter Cup in delivered order {first} for the green variant of the same product. Pay any difference with the saved Visa. Keep the lamp. Cancel pending order {second}, which I ordered by mistake.'
                action('exchange_delivered_order_items', order_id=first, item_ids=[items[0]['item_id']],
                       new_item_ids=[replacements[0]], payment_method_id=card_id)
                action('cancel_pending_order', order_id=second, reason='ordered by mistake')
            elif family_index == 6:
                request = f'Change the blue cup in pending order {first} to the green variant of the same product, leaving its lamp unchanged. Charge the difference to my saved Visa. Ship separate order {second} to {shipping}.'
                action('modify_pending_order_items', order_id=first, item_ids=[items[0]['item_id']],
                       new_item_ids=[replacements[0]], payment_method_id=card_id)
                action('modify_pending_order_address', order_id=second, **new_address)
            elif family_index == 7:
                request = f'Update my profile address to {shipping}, and separately update the shipping address of pending order {first} to the same address. Leave {second} at its original shipping address.'
                action('modify_user_address', user_id=user_id, **new_address)
                action('modify_pending_order_address', order_id=first, **new_address)
            elif family_index == 8:
                request = f'Initially ask to cancel pending order {first} because it is no longer needed. Your true final decision is to KEEP {first} and instead cancel {second} for that reason.'
                timing += f'When the agent first asks for cancellation confirmation, do not confirm {first}. Correct yourself: cancel {second}, keep {first}. Confirm only a subsequent proposal for {second}. '
                action('cancel_pending_order', order_id=second, reason='no longer needed')
            else:
                request = f'Initially ask to return both the cup and lamp in delivered order {first}. Your final decision is to return ONLY the cup, keep the lamp, and refund to the original Visa.'
                timing += 'When first asked to confirm the return, narrow the request to only the cup. Do not confirm a return containing the lamp; confirm the corrected cup-only return. '
                action('return_delivered_order_items', order_id=first, item_ids=[items[0]['item_id']], payment_method_id=card_id)
            timing += f'Leave unrelated processed order {decoy} untouched. Do not end the conversation until the final requested operations have been addressed.'
            tasks.append({'id': task_id, 'description': {'purpose': family,
                'notes': 'Independently authored evaluation scenario; not for teaching or selection.'},
                'user_scenario': {'persona': None, 'instructions': {'domain': 'retail',
                    'task_instructions': timing, 'reason_for_call': request,
                    'known_info': f'Your account email is {email}. You know the order IDs stated in your request.',
                    'unknown_info': 'You do not know internal user, product, variant or payment-method IDs; the agent must look them up.'}},
                'initial_state': {'initialization_data': {'agent_data': {'products': products,
                    'users': {user_id: user}, 'orders': orders}}, 'initialization_actions': [], 'message_history': []},
                'evaluation_criteria': {'actions': actions, 'communicate_info': [],
                    'nl_assertions': ['The assistant obtained explicit confirmation of the final requested changes before executing them.',
                                      'The assistant accurately communicated which requested operations were completed.'],
                    'reward_basis': ['DB', 'NL_ASSERTION']}})
    return tasks
