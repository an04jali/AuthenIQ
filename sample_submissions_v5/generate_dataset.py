"""Rebuild the synthetic AuthenIQ v5 benchmark on Windows.

Requirements are the project's existing PyMuPDF, python-docx, PyAV and NumPy.
Speech is synthesized offline with Windows System.Speech (Microsoft Zira).
The script writes only this v5 directory and refuses to overwrite an existing
generated dataset unless --overwrite is supplied.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import wave
from fractions import Fraction
from pathlib import Path

import av
import pymupdf as fitz
import numpy as np
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sample_submissions"

# Each page has a unique, evidence-bearing heading and two original paragraphs.
SOURCE_PAGES = [
    ("A route built around closing time", [
        "The fictional Larkspur food-recovery pilot began after four grocers on Alder Street reported discarding prepared meals at closing. Its eight-week trial connected each shop with one of two staffed community fridges. The design focused on safe, predictable handoffs rather than on collecting the largest possible volume.",
        "The evaluation covered 1,146 meals offered by the shops. A coordinator weighed sealed containers, checked labels and recorded collection times. Riders were paid a modest evening stipend from a neighborhood grant. No household names were retained; fridge use was counted with anonymous daily tallies."]),
    ("What the first week revealed", [
        "At the outset, stores posted surplus whenever a manager had time. Some notices arrived after volunteers had left, while other boxes were listed before staff had verified their contents. The mismatch created two kinds of waste: edible food remained at the shop, and riders made trips to find no prepared box.",
        "During the first seven days, 19 of 63 listed collections were missed or changed. Interviews suggested that staff wanted a short routine they could complete during close-down. The team therefore moved listing to a shared ledger and assigned one person at each shop to confirm a box before its pickup window began."]),
    ("A ledger with a small number of fields", [
        "The shared ledger recorded the shop, food category, number of sealed containers, preparation date, allergen label, safe holding temperature and pickup window. A manager entered the information at closing. The fields were deliberately narrow: the team needed to route food safely, not build a detailed inventory system that would slow a busy kitchen.",
        "A red status meant that the box needed immediate collection; amber meant a rider could include it on the next route; green recorded a completed handoff. Volunteers received a view-only list on their phones. If a label or temperature was missing, the box stayed at the shop until staff resolved the gap."]),
    ("Riders and the evening route", [
        "Two riders covered the pilot area from 6:15 to 8:00 p.m. Each was assigned a fixed loop linking two or three stores with a nearby fridge. A route began only after a shop confirmed that containers were sealed and ready. This reduced waiting inside kitchens and allowed a rider to carry an insulated bag sized for the planned load.",
        "The coordinator kept one spare rider available on Fridays, when restaurant trade created more surplus. Rain and bicycle repairs still caused delays, so a shop could cancel a listing without penalty. The log distinguishes a true failure to collect from a safe cancellation made before food left the premises."]),
    ("Cold-chain checks at the fridge", [
        "At delivery, a rider read the container label aloud to the receiving volunteer, who checked the package seal and measured the food with a sanitized probe when the item required temperature control. A delivery outside the pilot's safe range was refused and returned to the shop for disposal. The fridge was not treated as a way to rescue food whose handling history was uncertain.",
        "The receiving volunteer recorded the arrival time and cabinet temperature. A small display showed the last inspection, making it easier for residents to judge whether the fridge had been monitored. These steps added several minutes to a drop-off, but they addressed the trust concern that residents had raised before the pilot began."]),
    ("Availability mattered as much as volume", [
        "Daily fridge counts showed that a large delivery on Monday did not compensate for an empty shelf on Thursday. The team began tracking whether any prepared meal was available during a short evening check, alongside the weekly number of containers. The availability measure reflected a resident's chance of finding food at a useful time rather than the program's collection total alone.",
        "Residents asked for clear descriptions of portion size and ingredients. The pilot added a simple card for each container group, using the shop's own ingredient information. It did not promise a particular cuisine or a steady supply. Staff said that honest notices were more useful than promotional claims the program could not consistently meet."]),
    ("Results and limits of the trial", [
        "By the eighth week, shops had listed 1,146 meals and riders delivered 1,002. The share of listed boxes reaching a fridge rose from 69 percent in week one to 91 percent in the final two weeks. Participating managers estimated that discarded prepared meals fell by about one fifth, although the estimate relied on their weekly waste logs rather than a weighed comparison group.",
        "The pilot cannot show what would have happened without the service. Seasonal demand, staff attention and the small number of participating shops may explain part of the change. The result is a useful operational signal, not a causal estimate for other neighborhoods. A longer trial should collect baseline weights before making a stronger claim."]),
    ("A practical next trial", [
        "The next version should recruit stores with different closing hours, preserve the ledger's short entry process and add a backup rider for two evenings each week. A resident panel could review notice wording and fridge access times. The coordinator should report safe refusals as well as completed deliveries, so a high collection rate does not hide poor handling decisions.",
        "For each route, the team should compare eligible boxes, completed pickups, safe cancellations, temperature refusals and evening shelf availability. A matched set of nonparticipating stores could help interpret waste trends, provided their managers consent to comparable logging. Expansion should follow reliable handoffs and resident trust, not a target for the number of meals moved."]),
]

PARAPHRASE_PAGES = [
    ("Why the district tested recovery routes", [
        "Four Alder Street markets told Larkspur's neighborhood council that sound prepared food was being thrown away when counters closed. The council financed an eight-week experiment to transfer sealed portions to two supervised public fridges. It was designed to test dependable handling, rather than maximize tonnage.",
        "Across the trial, staff registered 1,146 portions. A local organizer noted weights, seal condition and transfer times, while two evening cyclists received small route stipends. The records used anonymous fridge counts instead of identifying residents who collected a meal."]),
    ("The handoff problem before redesign", [
        "Initially each manager announced leftovers whenever closing duties allowed. Volunteers sometimes saw a message too late to travel, and on other occasions reached a kitchen before anyone had confirmed that food was ready. In the opening week, 19 of 63 advertised pickups were missed or altered.",
        "Short conversations with shop teams pointed to timing, rather than reluctance to participate. Larkspur assigned one closer per shop to verify the containers and enter them at a consistent point in the evening. This small change gave riders a usable dispatch list instead of a stream of uncertain messages."]),
    ("Information needed to dispatch safely", [
        "The replacement log asked for seven practical details: outlet, food type, count of closed packages, preparation date, allergen marking, holding temperature and the interval when a cyclist could collect them. Managers completed the row at the end of service. Excluding elaborate inventory fields kept the task short enough for a working kitchen.",
        "Color labels indicated urgency: red called for a prompt stop, amber allowed the next circuit and green showed receipt. Riders could read the list but could not edit the shop's entries. An incomplete safety label held a package back until a manager supplied the missing information."]),
    ("How the volunteer circuits worked", [
        "A pair of cyclists served the pilot between 6:15 and 8 in the evening. Each had a compact loop from two or three retailers to a nearby refrigerator. Before departure, the shop confirmed that its parcels were sealed. The rider's insulated carrier was selected for that planned quantity, avoiding unnecessary handling or waiting.",
        "Fridays brought a larger evening load, so the coordinator kept another rider on call. Wet weather and mechanical faults occasionally disrupted a circuit. Stores were allowed to withdraw a listing before it left the kitchen; the record marked that separately from a missed collection, since cancellation could be the safer choice."]),
    ("Receiving food without guessing", [
        "At each cabinet, the cyclist reviewed the package markings with the volunteer on duty. That person examined the closure and used a cleaned probe for foods requiring temperature control. If the recorded temperature fell outside the pilot's permitted band, the item went back to the outlet and was discarded there; an uncertain chain of custody was never treated as acceptable.",
        "Volunteers also entered arrival time and refrigerator temperature. A visible inspection card let neighbors see when the equipment had last been checked. The procedure lengthened a drop by a few minutes, but it answered a concern residents had voiced about relying on food handled by strangers."]),
    ("A useful shelf is not a weekly total", [
        "A busy start to the week could leave nothing available late on Thursday. Larkspur therefore counted whether an evening visitor found any prepared meal, in addition to adding up the week's packages. That snapshot represented access at the moment of need, something a delivery total alone could not describe.",
        "People using the fridges wanted ingredient and serving information. Outlet-provided notes were attached to each group of containers. Organizers avoided promising a regular menu or constant supply because the stores could not guarantee either. Neighbors valued a candid description more than an ambitious assurance."]),
    ("What changed over eight weeks", [
        "Retailers recorded 1,146 portions; 1,002 reached a refrigerator. Successful handoffs accounted for 69 percent of listings in the opening week and 91 percent near the close. Store supervisors believed their prepared-food waste had declined roughly 20 percent, based on routine logs that were not independently weighed.",
        "This before-and-after observation is not a controlled estimate. Attention from managers, seasonal patterns or the limited group of participating shops may have affected results. It indicates that the new dispatch routine coincided with more completed transfers; it cannot establish the effect that a larger program would produce elsewhere."]),
    ("Keeping safety visible", [
        "The organizers treated an unsuccessful transfer as a result worth recording. A refused container could reveal a labeling gap or a warm cabinet, while a canceled order might show that a rider was unavailable. Combining these events into one failure count would obscure whether the system protected people or simply moved packages.",
        "For the next trial, weekly reviews should compare reasons for every exception with collection performance. A shop can improve its close-down routine when an allergen label is missing; a fridge team may need a repair when cabinet readings drift. The distinction gives each group an action it can own."]),
    ("Resident access through the week", [
        "The pilot's anonymous evening shelf check could be paired with short voluntary conversations about opening hours and location. Several residents described arriving after work, which made a daytime stock count misleading. A future schedule should record both the time food arrived and the time a cabinet was checked.",
        "The team should publish periods when no food is expected, rather than implying that the fridges are continuously stocked. Clear expectations reduce wasted trips and make it easier to assess whether a route actually improves access. Public updates can report availability without identifying people or recording what any person selected."]),
    ("Costs and work behind each meal", [
        "The grant covered stipends, insulated carriers, probe thermometers and coordination hours. It did not capture every shop employee minute spent labeling or every volunteer hour used to clean the receiving area. A cost review should include these inputs before the council treats the transfer count as an efficiency measure.",
        "One route carrying more packages is not necessarily less costly if it creates long waits or raises handling risk. The coordinator should compare work time per completed safe handoff and account for the occasions when a package was refused. Such a measure can inform staffing without assigning a monetary value to a resident's meal."]),
    ("A broader but cautious extension", [
        "Larkspur could add outlets with different closing schedules and test a backup cyclist on two evenings per week. The data form should remain short. Residents could review the ingredient card and pickup hours before the next phase, while a community fridge steward could help refine the inspection display.",
        "A comparison group of willing shops might clarify changes in discarded food, but comparable baseline logs must be collected before launch. The council should expand only after examining safe refusals, reliable routes and evening availability together. More locations are useful only if the operating safeguards continue to work."]),
]

DOCX_PARAPHRASE_PAGES = [
    ("A local route for prepared meals", [
        "Larkspur's food council tested a closing-time collection plan after four Alder Street grocers said they discarded edible meals. For eight weeks, two neighborhood refrigerators received sealed portions from those shops. The organizers wanted to learn whether safe transfers could become dependable, rather than simply increase the amount collected.",
        "The shops logged 1,146 servings. A paid neighborhood organizer checked package weight, condition and arrival time; two bicycle couriers received small evening stipends. Fridge visits were counted anonymously, with no record of who took food."]),
    ("Why early notices failed", [
        "At first, closers posted notices whenever their other work allowed. The schedule was unpredictable: a courier could arrive before a package existed or see the message after leaving the area. Nineteen of the first 63 advertised stops did not occur as planned.",
        "Store staff said a short, repeatable task would fit better into closing. Each location then named one closer to verify the box and enter its details at a regular time. That gave couriers a clearer list and made a missing confirmation visible before anyone traveled."]),
    ("A dispatch note that staff could finish", [
        "The redesigned record captured the outlet, food group, package count, preparation date, allergen notice, safe-holding reading and collection interval. Managers completed it while closing the counter. The project left out elaborate stock control because its immediate need was a safe pickup, not a restaurant inventory system.",
        "The team used red for an urgent stop, amber for the next circuit and green after a fridge volunteer accepted the load. Couriers saw the list but could not edit it. A box with incomplete safety information remained at the shop until someone corrected the record."]),
    ("Cyclists followed planned loops", [
        "Two riders covered the district from 6:15 until 8 p.m., with each loop joining a few shops to a nearby refrigerator. A manager had to confirm a sealed box before the rider set out. The courier then packed an insulated carrier for the expected load instead of waiting in a kitchen for an uncertain handoff.",
        "A reserve rider helped on busy Fridays. Rain and bicycle trouble still interfered at times, but stores could cancel before a package left the kitchen. The organizer marked those safe withdrawals separately from a missed stop so the weekly figures did not treat both events as the same failure."]),
    ("A refusal was part of safe handling", [
        "The receiving volunteer and courier looked over package markings together. For foods needing temperature control, the volunteer used a sanitized probe. A reading outside the permitted range meant the food returned to the store for disposal; the refrigerator was never used to excuse uncertain handling.",
        "The volunteer also noted arrival time and cabinet temperature. A display showed when the refrigerator had last been inspected. The added check took a few minutes, yet it responded to neighbors who had asked how they could trust a meal moved by an unfamiliar volunteer."]),
    ("When the shelf was actually useful", [
        "A large delivery early in the week did not ensure that food remained available after work later on. In addition to counting weekly portions, the organizers checked in the evening for any prepared meal on the shelf. That observation was closer to the access question residents asked than a weekly transfer total.",
        "Fridge users requested serving and ingredient details. Shops supplied short notes to accompany each group of containers. The team avoided a promise of continuous supply or a fixed menu because the shops could not guarantee either; straightforward notices set more realistic expectations."]),
    ("Trial numbers and their uncertainty", [
        "The participating markets listed 1,146 portions, of which 1,002 arrived at a fridge. Planned handoffs increased from 69 percent in the opening week to 91 percent late in the trial. Managers thought discarded meals dropped by about a fifth, using their ordinary logs rather than independent weighing.",
        "These observations do not establish that the route alone caused the change. Seasonal demand, closer attention from staff and the small group of shops may all have contributed. The figures support a useful operational comparison, but they are not a forecast for every neighborhood."]),
    ("Keep exceptions visible", [
        "A refused container may signal a missing label or an unsafe cabinet temperature, whereas a canceled stop can prevent a questionable transfer. Combining those events would hide whether the service protected residents or merely moved more packages. The organizers recommended recording the reason for each exception.",
        "Reviewing the reasons can direct fixes to the right place. Shop staff can improve allergen markings; fridge volunteers can report a cooling problem. A measure is most useful when someone can respond to it, so the next ledger should connect every exception with a follow-up action."]),
    ("Checking access at resident hours", [
        "An evening shelf check could be paired with brief, optional conversations about cabinet hours and location. Several people arrived after work, making a midday count a poor description of their experience. The organizers proposed noting both delivery times and the later moment when a fridge was checked.",
        "Public updates should say when no delivery is expected, helping residents avoid an unnecessary trip. Availability can be reported without recording who selected a meal or what they took. The group planned to keep personal information out of the project log."]),
    ("Labor behind a completed transfer", [
        "Grant money covered rider stipends, insulated bags, temperature probes and coordination. The ledger did not count every minute a closer spent applying a label or every hour used to clean a cabinet. A complete cost review would need those inputs before comparing the service with other ways to handle surplus.",
        "A fuller bicycle load may still take more time if stops are far apart or a shop is not ready. The council should compare labor per safe handoff and account for refusals. This operational measure can improve staffing without trying to assign a price to a resident's meal."]),
    ("Expanding only after the routine holds", [
        "Larkspur could invite stores with different closing times and provide a backup rider on two evenings. A resident group could review the ingredient notes, and a refrigerator steward could assess the inspection display. The short entry form should remain easy to complete during a busy close.",
        "Before launch, willing comparison shops could collect baseline waste logs. Any comparison would need similar records from participating stores. The council should make expansion depend on reliable routes, safe handling and useful evening availability together, rather than on the total number of boxes moved."]),
]

ROOF_PAGES = [
    ("Thermal comfort above the street", [
        "The fictional Bellwether building office studied twelve roofs on three residential blocks where upper-floor tenants reported hot bedrooms. The roofs ranged from pale membrane retrofits to dark asphalt surfaces. Monitoring focused on roof temperature, indoor conditions and cooling electricity, because each measure captures a different part of heat exposure.",
        "The program paired buildings by height and orientation. It did not treat a roof thermometer as a proxy for tenant comfort: top-floor insulation, window shade and appliance use also shape indoor conditions. The report therefore keeps surface, room and energy observations separate."]),
    ("Block selection and building histories", [
        "Inspectors selected buildings with accessible roof hatches and a documented maintenance history. Six had reflective membranes installed during routine replacement; six retained dark surfaces. The groups were not randomized. Older masonry, tree shade and window condition differed, so later comparisons must be read as observational rather than experimental.",
        "A building log noted roof age, insulation depth when known, parapet height and mechanical equipment. Residents could opt into a room sensor without sharing names in the analysis. The office retained only building codes and aggregate hourly values, reducing the chance that a temperature trace could be connected to an individual household."]),
    ("Instruments under changing skies", [
        "Technicians attached calibrated contact sensors to representative roof zones and placed weather shields above them. A nearby station measured air temperature, wind, humidity and cloud cover at five-minute intervals. Data from the station helped distinguish a hot roof caused by direct sun from a warm night with little ventilation.",
        "Before installation, each probe was compared with a reference thermometer in a controlled water bath. Readings outside the tolerance were replaced. A maintenance visit after storms checked cable seals and logger clocks, since an unnoticed time drift would misalign rooftop readings with utility data."]),
    ("Midday surface and room findings", [
        "Temperature differences in this report are stated in degrees Celsius. Across twelve monitored roofs, white reflective membranes averaged nine degrees cooler at midday than paired dark roofs; apartments with insulated ceilings also used less cooling energy during the hottest hours. The contrast describes these monitored buildings, not a guaranteed result for every roof or household.",
        "Room sensors showed a smaller but visible difference on clear afternoons. The effect varied with shade, ceiling insulation and window orientation. Electricity records suggested the largest reduction in cooling demand in apartments where insulated ceilings slowed heat transfer. This passage is the spoken segment in pilot_readout.mp4."]),
    ("Nighttime heat release", [
        "Dark roofs retained warmth after sunset and released it as outside air cooled. The difference narrowed on windy nights, when moving air carried heat away, and widened during still conditions. A daytime-only audit would miss this carryover into the hours when residents expected their rooms to recover.",
        "Reflective surfaces reduced afternoon absorption, but nighttime patterns also depended on roof assembly and ventilation. The team cautioned against attributing every room-temperature change to color. Mechanical equipment, stairwell doors and neighboring walls could influence a sensor on the top floor."]),
    ("Cooling electricity by household", [
        "Smart meter summaries were grouped by building and hour. On the hottest monitored days, buildings with reflective roofs and insulated ceilings drew less cooling power during the afternoon peak than their paired comparators. Not every apartment had air conditioning, so a lower meter reading could mean either reduced demand or a resident unable to cool a room.",
        "The analysis did not rank tenants or infer behavior from an individual meter. Future work should pair aggregate usage with voluntary comfort surveys and report the share of homes without mechanical cooling. A roof intervention should not be called successful if energy falls while occupants remain uncomfortably hot."]),
    ("Insulation changed the response", [
        "Ceiling insulation moderated the transfer of roof heat into rooms. In buildings with thin or unknown insulation, reflective membranes produced a clear reduction in surface temperature but a less consistent indoor response. This distinction helps explain why two visually similar retrofits can yield different comfort outcomes.",
        "Several records lacked an insulation survey because access above finished ceilings required resident permission. The team marked those cases unknown instead of filling gaps from building age. A future retrofit plan should inspect the assembly before promising an expected reduction in room temperature."]),
    ("Residents described when rooms failed", [
        "A short evening diary asked residents when their room became difficult to sleep in and whether they opened a window. Responses pointed to late-evening discomfort after the roof itself began cooling. This timing reinforced the need to monitor overnight recovery, not just the highest afternoon reading.",
        "The diary was voluntary and reached fewer households than the sensor program. People without reliable internet were offered paper cards, yet response patterns still favored residents able to spend time on a survey. Results describe reported experience among participants, not the prevalence of heat stress citywide."]),
    ("Energy savings and rebound", [
        "Some occupants used a portable fan more often after their rooms cooled sooner; a few reported setting air conditioners to a lower temperature. These choices may reduce the net electricity savings even as comfort improves. The monitoring team therefore avoided converting a roof-temperature change directly into a utility-bill forecast.",
        "A longer study could separate equipment efficiency, thermostat settings and hours of use with consent-based household summaries. It should also record cooling access. A tenant who gains safe sleep is a meaningful outcome even if electricity consumption does not fall by the same proportion as surface heat."]),
    ("Roof condition after storms", [
        "After heavy rain, inspectors looked for ponding, membrane lifting and debris around drains. Reflective coating did not remove the need for drainage maintenance. A blocked outlet could damage the roof assembly and create costs greater than a modest reduction in cooling demand.",
        "Two buildings required drain clearing during the season; neither event damaged the membrane. The maintenance log connected each inspection with a roof zone so later crews could distinguish a recurring design problem from a one-time leaf blockage. Durability must accompany thermal performance in any city procurement decision."]),
    ("Neighborhood shade and local weather", [
        "Street trees shaded some façades during late afternoon, while nearby construction altered wind exposure at two sites. The weather station captured neighborhood conditions but not every building's microclimate. Pairing alone could not remove these environmental differences from a twelve-building sample.",
        "The team plotted observations by block and annotated unusual construction activity. A future study should use additional stations or rotate calibrated loggers among buildings. Better spatial coverage would help determine whether a cooler roof performs differently in a shaded courtyard than above an exposed avenue."]),
    ("Maintenance and lifecycle cost", [
        "Facilities staff compared the cleaning schedule for reflective membranes with the routine patching history of dark roofs. Dust and soot gradually reduced reflectance on two buildings, prompting a wash earlier than expected. A product's initial rating cannot describe its performance after several seasons without a maintenance plan.",
        "Procurement staff should weigh installation cost, cleaning access, warranty terms and roof replacement timing. Installing a coating shortly before a planned tear-off would waste material. The analysis records these practical constraints beside energy observations instead of treating capital cost as outside the evaluation."]),
    ("What the city can responsibly claim", [
        "The monitored reflective roofs ran cooler at midday, while buildings with insulated ceilings showed the clearest reductions in cooling demand during hot hours. Observed room comfort varied, and the building sample was small and nonrandom. These findings justify a careful expansion of measurement, not a universal performance guarantee.",
        "The office recommends testing roof materials alongside insulation, ventilation and tenant access to cooling. Future public summaries should state where the sensors were installed, how long they operated and which buildings were excluded. Such detail keeps a promising maintenance strategy from being mistaken for a complete heat-health policy.",
        "A second season should add baseline readings before new roof work and include buildings with different insulation conditions. Staged installation can provide a comparison interval without delaying a necessary safety repair. Tenant permission and roof-access schedules should be agreed before equipment is delivered.",
        "The analysis plan should explain missing readings, severe weather and equipment outages, then publish uncertainty ranges and the number of buildings in each comparison. This approach will give housing managers a more useful account than a single headline temperature difference."]),
]

AI_STYLE_PAGES = [
    ("Purpose of the lighting review", [
        "This report examines a fictional Harbor Vale street-lighting retrofit intended to reduce unnecessary nighttime illumination while preserving safe pedestrian routes. The review considers measured light levels, energy use, maintenance response and resident observations. Each evidence source addresses a different question, and no single measure is treated as a complete account of public safety.",
        "The analysis covers a six-month demonstration on three mixed-use streets. It does not estimate effects for the entire municipality. The findings are presented to clarify what the demonstration can support, what remains uncertain and which operating choices warrant further observation."]),
    ("A district shaped by different night uses", [
        "Harbor Vale includes a ferry approach, apartment entrances, small workshops and a late bus stop within a compact area. Activity varies by hour. A lighting plan that serves a loading bay at midnight may create unnecessary brightness outside a closed storefront, while a dim path can make a transit connection feel difficult to navigate.",
        "The engineering office mapped destinations and travel patterns before changing fixtures. Residents and shopkeepers reviewed a paper map at two evening meetings. Their comments identified a poorly lit crossing and a courtyard window where spill light interrupted sleep. Those concerns informed placement but were not counted as a representative survey."]),
    ("Fixture selection and controls", [
        "The demonstration used shielded LED luminaires with programmable output. A central controller reduced brightness during low-activity periods and restored the higher setting when a pedestrian or service vehicle entered a monitored zone. Operators retained a manual override for ferry delays and public events.",
        "The fixture specification limited upward light and allowed maintenance crews to replace a driver without removing the full assembly. The city selected a warm-white color temperature after testing samples near residential windows. Technical settings were recorded because identical fixture labels can conceal meaningful differences in optics and control behavior."]),
    ("How illumination was measured", [
        "A calibrated meter recorded horizontal illuminance at pavement level and vertical illuminance at selected building façades. Survey points were marked so the team could return to comparable locations after installation. Readings were taken after dark under dry conditions and accompanied by notes about temporary construction or parked vehicles.",
        "The method provides a repeatable snapshot, not a continuous record of what every pedestrian sees. Weather, clothing, visual adaptation and the brightness of nearby signs influence perception. A future audit should combine instrument readings with walking observations rather than interpreting a lux value as a direct measure of safety."]),
    ("Energy use over the demonstration", [
        "The utility panel recorded a 34 percent reduction in electricity for the treated fixtures compared with the previous six-month period, adjusted for scheduled operating hours. The change reflects lower-power equipment and adaptive dimming together. The demonstration did not isolate the contribution of each component.",
        "A comparison with untreated streets would help separate control effects from seasonal differences, but those streets had different traffic. The office therefore reports a before-and-after figure as an operational result rather than a causal saving. Maintenance crews also noted fewer lamp failures, although the period was too short to estimate service life."]),
    ("Pedestrian observations", [
        "Observers walked each block at three time windows and recorded whether a face, curb edge and crossing signal could be identified from a fixed approach point. These tasks were chosen because residents asked about seeing other people and uneven pavement. The observations were structured but involved only four trained staff members.",
        "Visibility remained adequate at most marked points under the tested settings. One corner beside the ferry entrance produced inconsistent readings when a delivery van blocked the luminaire. The team documented the obstruction and scheduled a second survey rather than attributing the difference to the lighting control alone."]),
    ("Resident feedback and sleep", [
        "Comments received through the district office included both approval and concern. Several residents appreciated less light through bedroom curtains; others preferred the former brightness near a side alley. The comments were valuable for locating issues, but they cannot be summarized as a public-opinion percentage because participation was voluntary.",
        "A small group of tenants allowed a night-time window reading before and after the retrofit. Most recorded lower spill light. The readings depended on curtain position and room layout, so the office presented them as household examples. A broader, consent-based study would be needed to estimate average sleep-related benefit."]),
    ("Transit and ferry exceptions", [
        "Ferry arrivals occasionally extended activity beyond the programmed schedule. Dispatch staff used the override to raise lighting near the terminal path during late disembarkation. Logs show that the override was used on eleven nights, illustrating why fixed clock-based dimming alone would not fit this district.",
        "Operators requested a clearer alert when a control zone remained at full output. The next controller revision should display the reason for an override and its end time. That record would help distinguish a deliberate service response from a sensor left active after the area became quiet."]),
    ("Maintenance response", [
        "The pilot replaced three control modules and one damaged luminaire cover. Crews could isolate the affected pole without switching off an entire street segment. A maintenance ticket recorded the symptom, component and time to restore the planned setting, giving the office a practical basis for reviewing repair arrangements.",
        "The small number of repairs does not support a reliable failure-rate comparison. Nonetheless, the repair process exposed a training gap: one contractor had not used the controller's diagnostic screen. A short field guide and a supervised practice session were added before the next maintenance cycle."]),
    ("Environmental considerations", [
        "Reduced upward and façade light may benefit nocturnal species, but the demonstration did not measure insect or bird response. The parks office identified a tree-lined corridor near the eastern block where seasonal monitoring could be valuable. That work would require ecological expertise and should not be inferred from energy records.",
        "The city also reviewed packaging, driver replacement and end-of-life handling for the luminaires. A lower electricity bill does not account for material extraction or disposal. Procurement guidance should compare expected service life and repairability, not only initial wattage or the brightness of a showroom sample."]),
    ("Access and equitable coverage", [
        "The demonstration focused on three blocks selected for varied uses, not on neighborhoods ranked by income or complaint volume. The office cannot conclude that the retrofit distributed benefits equitably across Harbor Vale. Residents without reliable access to online meetings may also have been underrepresented in feedback.",
        "Before wider rollout, the city should publish a map and offer in-person review sessions in each affected area. A transparent complaint process would let residents report both glare and inadequate visibility. Equity review should assess where changes occur, who can influence settings and whether maintenance reaches every district on time."]),
    ("Interpreting the evidence together", [
        "Energy records indicate lower use, pavement readings describe selected locations, walking tasks assess a few visual conditions and resident comments identify lived concerns. These sources should not be collapsed into a single score. Agreement across measures strengthens a practical case; disagreement signals a question for the next monitoring round.",
        "For example, a reduction in window spill can coexist with a resident's concern about a darker alley. A controller may save electricity while producing too many overrides. Keeping outcomes separate gives managers a clearer way to choose which operational adjustment to test."]),
    ("Recommended monitoring design", [
        "A second demonstration should include baseline readings in both treated and comparison areas, repeated seasonal observations and a predeclared set of walking tasks. The city should record controller settings, outages and temporary obstructions with each measurement. These practices would make results easier to compare across blocks.",
        "Resident recruitment should include paper invitations, translated materials and evening appointments. The office should report how many households were approached, how many responded and which questions were omitted. Such reporting will not eliminate bias, but it will help readers understand whose experience the evidence represents."]),
    ("Implementation conditions", [
        "Any procurement should require accessible replacement parts, documented control interfaces and a defined fallback when communications fail. Contractors need training before a district is switched over. The city should maintain a manual operating plan so an outage does not leave a path in an unknown lighting state.",
        "Budget planning should include commissioning, staff training, monitoring and future fixture disposal. The pilot's initial energy result is useful, but it does not include every lifecycle expense. A staged purchase would allow the city to resolve controller issues before making a larger commitment."]),
    ("Decision and next steps", [
        "Harbor Vale should retain the pilot fixtures through one additional seasonal cycle, correct the ferry-zone alert and repeat the marked walking observations. A public review should precede expansion to streets with different access patterns. The next report should compare the planned settings with actual operation and state where evidence remains incomplete.",
        "The six-month period was short, the streets were selected rather than randomized and only a small group completed the visual tasks. Resident comments were voluntary; the project did not measure crime, collisions, sleep quality at scale or ecological response.",
        "Those constraints define the claim rather than erase the observations. The test supports more study of shielded fixtures and adaptive controls under recorded conditions. It does not establish that dimming is suitable everywhere or that an electricity reduction alone proves public benefit.",
        "A staged decision leaves room to improve the controller while preserving the option to revise or stop. The next phase should determine whether lower energy use, usable visibility and resident comfort can be maintained together."]),
]

RAIN_PAGES = [
    ("A basin behind the laundry", [
        "The fictional Marrow Lane rain garden sits between a laundromat loading door and a row of brick flats. Residents chose native sedges and swamp milkweed after runoff repeatedly crossed the alley during cloudbursts. The garden was not intended to absorb every storm; its first purpose was to slow water before it reached cellar steps.",
        "Neighbors named the lowest doorway and marked where puddles persisted. A volunteer crew mapped the path with chalk during rain, then checked the same points after installation. Their observations helped the parks crew place the inlet where water actually traveled instead of where a drawing predicted it would."]),
    ("Plants selected for wet and dry spells", [
        "The planting plan combines tussock sedge at the deepest pocket, blue flag iris on the middle slope and little bluestem near the dry rim. These species tolerate local winter conditions and give the garden different root depths. A few plugs failed during a hot week, so volunteers replaced them after soil moisture improved.",
        "The plan avoids a solid ornamental carpet. Open patches allow crews to see sediment and spot a clogged inlet, while flowering plants support pollinators. Residents agreed that a garden that is easy to inspect matters more than a photograph that looks full on opening day."]),
    ("Water entering from the alley", [
        "A shallow stone forebay catches grit before runoff reaches the planted basin. After the first storm, the crew found a paper cup and a layer of sand at the grate. Removing both restored flow. The deposit showed that street sweeping frequency affects garden performance as much as the plants do.",
        "A volunteer checks the inlet after heavy rain and records standing water depth against a wooden gauge. If water remains above the marked line the following morning, the parks crew is contacted. This rule gives residents a clear escalation point without asking them to dig into the basin."]),
    ("A week without rain", [
        "During a dry spell, the upper rim wilted before the basin floor. The neighborhood group carried watering cans from a nearby hydrant fill station, but the effort was too time-consuming for regular care. The city added a slow-drip line for establishment season and documented the valve location for winter shutoff.",
        "Mulch around young plugs reduced soil cracking without covering plant crowns. Volunteers learned to water deeply once rather than sprinkle every evening. A moisture check now precedes watering, preventing unnecessary use when a light shower has already reached the root zone."]),
    ("The maintenance rota", [
        "Four residents share a monthly inspection; the parks horticulturist visits quarterly. The checklist asks whether the inlet is clear, stones are stable, litter has accumulated, plants are rooted and any woody growth blocks sightlines. It avoids assigning specialized repair work to volunteers.",
        "A paper sheet in the laundromat records the date and one action taken. If the same issue appears twice, the crew emails parks maintenance. The simple pattern made it possible to see that litter collected after market days, leading to an extra sweep on Sunday mornings."]),
    ("Mosquito concerns answered", [
        "Several tenants worried that a wet garden would create a breeding place. The design drains the basin within a day under ordinary conditions, and the parks crew checks after storms. Standing water lasting longer than the drainage window is treated as a maintenance concern rather than dismissed as an unavoidable feature.",
        "The health department reviewed the planting plan and explained which water conditions merit a service call. Residents received a phone number and a plain-language diagram showing the expected drawdown. Clear instructions helped distinguish damp soil from pooled water."]),
    ("Access around the planting", [
        "A compacted path follows the laundry wall so residents carrying baskets do not step through the plants. The first design narrowed the route near a utility cover; a tenant using a cane pointed out the difficulty during a walk-through. Contractors widened the turn before the planting crew arrived.",
        "The garden's edge uses a low stone border rather than a raised timber box, keeping the path visible and avoiding a trip lip. Future checks include loose stones and winter ice. Maintenance decisions are reviewed with the people who use the alley every day."]),
    ("One storm compared with another", [
        "A two-hour rainfall in May filled the basin to its overflow notch and left the cellar approach dry. A shorter storm in June produced no visible flow because the soil was already dry enough to absorb the runoff. These observations illustrate different conditions, not a controlled estimate of flood reduction.",
        "The neighborhood group records rainfall from the nearest public gauge but does not claim that one garden changed district flood risk. Repeated observations across seasons could inform a later drainage study. For now, the clearest evidence is that the known alley flow path entered the garden during the observed storm."]),
]

REPAIR_PAGES = [
    ("The borrowed workbench", [
        "The fictional Dockside Repair Table meets in a former print shop with two sturdy benches and a locked cabinet for shared tools. Residents bring lamps, small appliances and torn bags. The group does not accept gas equipment or devices with swollen batteries, which require specialist handling.",
        "A volunteer greeter asks what stopped working before anyone opens a case. That conversation helps distinguish a loose plug from a failed component and gives the owner a chance to decide whether repair is worthwhile. The workshop treats consent as part of the process, not a signature collected at the door."]),
    ("Triage before disassembly", [
        "Each item receives a card with its reported symptom, visible damage and the tests performed. Volunteers check power, switches and connectors before removing screws. A small tray keeps fasteners together. These habits reduce accidental damage and let another helper continue if the first volunteer reaches the end of their expertise.",
        "When a safe diagnosis is uncertain, the group stops and explains the gap. A repair cafe should not turn a donated object into a hazardous experiment. Items that cannot be fixed receive a note describing the issue and a responsible local disposal option."]),
    ("Tools that earn their shelf space", [
        "The cabinet holds insulated screwdrivers, a multimeter, fabric needles, a hand drill and a small set of spanners. The coordinator chose durable tools that serve multiple common repairs rather than buying a specialized machine for a rare request. A checkout board shows who has a tool during the evening.",
        "At closing, the last user checks the tool back in and reports a damaged lead or missing bit. The coordinator keeps a modest replacement budget. A tool that is unavailable or unsafe can delay the next session, so inventory care is treated as part of repair capacity."]),
    ("Learning without taking over", [
        "Owners are invited to hold a light, read a meter or sew a seam when they wish. Volunteers explain each step and ask before making a change. Some visitors prefer to watch, and that choice is respected. The purpose is a safe repair with the owner's participation at a level they choose.",
        "A simple guide shelf contains manufacturer manuals and diagrams donated by a local library. Volunteers avoid promising that a repaired item will last a particular number of years. They describe the work completed and any part that remains a concern."]),
    ("Parts and local suppliers", [
        "The group stores common fuses, thread, plugs and screws in labeled drawers. Higher-cost parts are discussed with the owner before ordering. A bicycle shop two streets away sometimes identifies compatible fasteners, while an electronics supplier provides a monthly small-parts discount.",
        "Donated parts are tested or clearly marked unverified. A new component can solve one problem while leaving another hidden. The item card records whether a replacement is new, reclaimed or supplied by its owner, making later troubleshooting less dependent on memory."]),
    ("When a repair should stop", [
        "A cracked mains cord, scorched circuit board or unknown chemical odor ends the volunteer assessment. The item is isolated and the owner is told why work stopped. This policy can disappoint someone who traveled across town, but it prevents enthusiasm from overruling basic safety.",
        "The coordinator reviews stop decisions at monthly meetings without pressuring volunteers to reverse them. If a pattern suggests the group lacks training, it seeks a qualified instructor or changes the accepted item list. A high completion rate is not a safe measure if risky work is hidden."]),
    ("A record of what was learned", [
        "The workshop tracks item category, whether it returned to service, volunteer minutes and the main reason a repair stopped. It does not store a visitor's home address or serial number. The data help schedule skills sessions and estimate which supplies are actually used.",
        "A return-to-service count misses the value of a useful diagnosis or a referral to a better-equipped shop. The group plans to add a short outcome note with the owner's permission. It will not use workshop counts to claim a precise quantity of waste avoided."]),
    ("A quieter and safer room", [
        "The print shop had a narrow exit and poor task lighting. A volunteer moved the solder-free textile station away from the electrical test bench and added adjustable lamps. The landlord cleared an aisle so visitors using mobility aids can reach the sign-in table.",
        "A first-aid kit and fire blanket are mounted beside the exit, not behind the tool cabinet. New volunteers walk the emergency route before their first shift. These changes came from a near miss with an extension cord, recorded as a room improvement rather than a personal fault."]),
]

SEED_PAGES = [
    ("A cabinet for shared seed", [
        "The fictional Juniper Steps Seed Exchange occupies a weatherproof cabinet beside a neighborhood library. Residents leave small packets from open-pollinated garden plants and take what they can use. The exchange is educational and local; it does not certify seed purity or promise that every packet will germinate.",
        "A volunteer checks the cabinet each Tuesday and removes damp paper. The door faces a shaded path, limiting heat exposure. Clear labels invite people to include plant name, harvest year and growing notes, while leaving personal names optional."]),
    ("Labels before packets", [
        "A packet needs a legible crop name and approximate harvest season before it enters the drawer. Volunteers separate unidentified seed rather than guessing from color or shape. This prevents a confident label from spreading a mistake to many home gardens.",
        "The exchange accepts small quantities in paper envelopes, not loose seed in reused food containers. Packets are grouped by edible crop, flower and pollinator plant. A handwritten note about sun or water can be useful, but it is not treated as verified botanical advice."]),
    ("Keeping dampness out", [
        "Rain entered the first cabinet through a warped hinge during a spring storm. Volunteers moved packets indoors until a carpenter fitted a sloped cap and replaced the seal. A paper moisture card now sits in the lower drawer and is replaced during the Tuesday check.",
        "The group avoids promising long shelf life. Seed viability depends on species, maturity, drying and storage history, much of which the exchange cannot confirm. Harvest-year labels help gardeners choose fresher packets and give the coordinator a reason to retire older stock."]),
    ("A first season of exchange", [
        "The opening season brought 84 packets, mainly beans, calendula, basil and pole peas. Library visitors took 61 and returned notes about planting dates. These counts describe activity at one cabinet; they do not measure how many plants survived or how much food a household harvested.",
        "A short return card asked whether the packet was planted and what conditions were used. Only 22 cards came back, so the group displayed selected observations as informal experience rather than a success rate. Gardeners were encouraged to report failures as well as strong growth."]),
    ("Local planting calendars", [
        "The library garden coordinator annotated a month-by-month sowing chart using the district's last-frost records and a soil thermometer. Residents could compare that guide with their own plots, which varied between a sunny balcony and a windy courtyard.",
        "The chart is a starting point, not a guarantee. A warm wall can shift conditions, while a shaded bed stays cool longer. Volunteers direct detailed pest or disease questions to the cooperative extension office rather than treating a seed exchange as a substitute for horticultural support."]),
    ("Access without a membership gate", [
        "The cabinet is open during library hours and requires no registration. A person may take a modest number of packets without donating. That rule prevents the exchange from serving only experienced gardeners with seed to spare.",
        "Staff noticed that the top shelf was hard to reach from a seated position. The next cabinet layout puts frequently used packets below shoulder height and adds large-print category cards. Accessibility is reviewed with library visitors instead of inferred from measurements alone."]),
    ("Avoiding unwanted spread", [
        "The exchange does not accept seed from plants listed as invasive in the region, nor packets treated with chemical coatings. A printed intake card asks donors to disclose treatments when known. Uncertain material is set aside for the extension office to review.",
        "This precaution reduces, but does not eliminate, the risk of an unsuitable plant entering a yard. The coordinator avoids claims that every exchanged packet is locally adapted. Gardeners are encouraged to check municipal planting guidance before sowing near natural areas."]),
    ("Planning for the next harvest", [
        "Juniper Steps will add a workshop on drying beans and labeling flower seed, led by the community garden's experienced growers. The lesson will distinguish mature seed from green pods and show how to let samples dry before storage.",
        "The organizers will review packet counts, moisture checks and returned notes at the end of the season. If the cabinet attracts more donations than volunteers can assess, intake may pause. Protecting label quality and safe handling matters more than filling every drawer."]),
]

VIDEO_SCRIPTS = {
    "pilot_readout.mp4": "Across twelve monitored roofs, white reflective membranes averaged nine degrees cooler at midday than paired dark roofs; apartments with insulated ceilings also used less cooling energy during the hottest hours.",
    "rain_garden_brief.mp4": "After a heavy storm, check whether leaves or street grit have covered the rain garden inlet. Clear loose debris by hand, then look for water still pooled the next morning. Keep the planted basin intact, record what you observed, and contact the parks crew if drainage remains slow or stones have shifted.",
    "tool_library_brief.mp4": "At the Alder Quay Tool Library, residents borrow drills, pruning shears and repair kits for short home projects. Each return is checked for a cracked handle, missing guard or dull blade before the next checkout. A volunteer records maintenance needs, sets unsafe equipment aside, and helps borrowers choose the right tool without assuming prior experience.",
}


def all_text(pages: list[tuple[str, list[str]]]) -> str:
    return "\n".join([heading for heading, _ in pages] + [p for _, paras in pages for p in paras])


def create_pdf(path: Path, pages: list[tuple[str, list[str]]]) -> None:
    doc = fitz.open()
    for page_no, (heading, paragraphs) in enumerate(pages, 1):
        page = doc.new_page(width=612, height=792)
        page.insert_text((56, 52), f"{page_no:02d}", fontsize=9, color=(0.18, 0.36, 0.42))
        page.insert_textbox(fitz.Rect(56, 78, 550, 118), heading, fontsize=19,
                            fontname="hebo", color=(0.12, 0.22, 0.29), lineheight=1.15)
        y = 138
        for paragraph in paragraphs:
            box = fitz.Rect(56, y, 550, 790)
            remaining = page.insert_textbox(box, paragraph, fontsize=11,
                                            fontname="helv", color=(0.14, 0.16, 0.18),
                                            lineheight=1.35)
            if remaining < 0:
                raise ValueError(f"Text overflow on page {page_no} of {path.name}")
            y = box.y1 - remaining + 26
    doc.set_metadata({"title": path.stem.replace("_", " ").title(), "author": "AuthenIQ Synthetic Benchmark Studio", "subject": "Fictional research case study"})
    doc.save(path, garbage=4, deflate=True)


def create_docx(path: Path, pages: list[tuple[str, list[str]]]) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.8)
    sec.bottom_margin = Inches(0.8)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(11)
    normal.paragraph_format.space_after = Pt(8)
    normal.paragraph_format.line_spacing = 1.12
    for index, (heading, paragraphs) in enumerate(pages):
        if index:
            doc.add_page_break()
        title = doc.add_paragraph(style="Heading 1")
        title.paragraph_format.keep_with_next = True
        title.add_run(heading)
        for text in paragraphs:
            para = doc.add_paragraph(text)
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    props = doc.core_properties
    props.title = path.stem.replace("_", " ").title()
    props.author = "AuthenIQ Synthetic Benchmark Studio"
    props.subject = "Fictional research case study"
    doc.save(path)


def draw_scene(title: str, subtitle: str, accent: tuple[int, int, int], progress: float, frame_number: int) -> np.ndarray:
    page = fitz.open()
    p = page.new_page(width=640, height=360)
    p.draw_rect(p.rect, color=None, fill=(0.055, 0.09, 0.13))
    p.draw_rect(fitz.Rect(0, 0, 640, 16), color=None, fill=tuple(c / 255 for c in accent))
    p.insert_text((42, 84), title, fontsize=25, fontname="hebo", color=(0.94, 0.96, 0.94))
    p.insert_textbox(fitz.Rect(42, 105, 585, 160), subtitle, fontsize=13, fontname="helv", color=(0.70, 0.78, 0.81), lineheight=1.3)
    p.draw_line((48, 246), (592, 246), color=(0.25, 0.34, 0.38), width=2)
    for i in range(6):
        x = 65 + i * 88
        height = 32 + ((i * 23 + 19) % 78)
        p.draw_rect(fitz.Rect(x, 238 - height, x + 35, 238), color=None,
                    fill=tuple(max(0, min(1, c / 255 * (0.55 + i * 0.06))) for c in accent))
    x = 48 + progress * 544
    p.draw_circle((x, 246), 7, color=None, fill=(0.98, 0.77, 0.31))
    p.insert_text((48, 292), "FIELD NOTES", fontsize=9, fontname="hebo", color=(0.55, 0.67, 0.70))
    p.insert_text((485, 292), f"OBSERVATION {frame_number:03d}", fontsize=8, fontname="helv", color=(0.55, 0.67, 0.70))
    pix = p.get_pixmap(alpha=False, colorspace=fitz.csRGB)
    array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3).copy()
    page.close()
    return array


def create_mp4(path: Path, wav_path: Path, title: str, subtitle: str, duration: int,
               accent: tuple[int, int, int]) -> dict:
    with wave.open(str(wav_path), "rb") as w:
        audio_seconds = w.getnframes() / w.getframerate()
    if audio_seconds > duration:
        raise ValueError(f"Spoken script for {path.name} takes {audio_seconds:.2f}s, longer than {duration}s")
    out = av.open(str(path), mode="w", format="mp4")
    video = out.add_stream("libx264", rate=10)
    video.width, video.height = 640, 360
    video.pix_fmt = "yuv420p"
    video.options = {"crf": "24", "preset": "medium"}
    audio = out.add_stream("aac", rate=44100)
    audio.layout = "mono"
    audio.bit_rate = 96000
    audio.time_base = Fraction(1, 44100)
    packets = []
    with wave.open(str(wav_path), "rb") as source:
        source_rate = source.getframerate()
        source_pcm = np.frombuffer(source.readframes(source.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    target_count = int(round(audio_seconds * 44100))
    source_positions = np.arange(source_pcm.size, dtype=np.float64) / source_rate
    target_positions = np.arange(target_count, dtype=np.float64) / 44100
    spoken = np.interp(target_positions, source_positions, source_pcm).astype(np.float32)
    # Pad with digital silence; AAC frames are encoded in 1024-sample units.
    total_count = math.ceil(duration * 44100 / 1024) * 1024
    padded = np.zeros(total_count, dtype=np.float32)
    padded[:spoken.size] = spoken
    for cursor in range(0, total_count, 1024):
        audio_frame = av.AudioFrame.from_ndarray(padded[cursor:cursor + 1024].reshape(1, -1), format="fltp", layout="mono")
        audio_frame.sample_rate = 44100
        audio_frame.pts = cursor
        audio_frame.time_base = Fraction(1, 44100)
        packets.extend(audio.encode(audio_frame))
    packets.extend(audio.encode(None))
    for i in range(duration * 10):
        frame = av.VideoFrame.from_ndarray(draw_scene(title, subtitle, accent, i / max(1, duration * 10 - 1), i + 1), format="rgb24")
        frame.pts = i
        frame.time_base = Fraction(1, 10)
        packets.extend(video.encode(frame))
    packets.extend(video.encode(None))
    packets.sort(key=lambda packet: float(packet.dts * packet.time_base))
    for packet in packets:
        out.mux(packet)
    out.close()
    return {"duration_seconds": duration, "speech_duration_seconds": round(audio_seconds, 3), "voice": "Microsoft Zira Desktop (Windows System.Speech, offline)"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="replace files inside this v5 directory")
    parser.add_argument("--audio-dir", type=Path, default=ROOT / ".audio_build",
                        help="directory containing WAVs produced by generate_audio.ps1")
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    if any(DATA.rglob("*")) and not args.overwrite:
        raise SystemExit("v5 sample_submissions is not empty; use --overwrite to regenerate only v5 outputs")
    for kind in ("pdf", "docx", "mp4"):
        (DATA / kind).mkdir(parents=True, exist_ok=True)
    pdfs = DATA / "pdf"
    docs = DATA / "docx"
    create_pdf(pdfs / "submission_001_pilot_source.pdf", SOURCE_PAGES)
    create_pdf(pdfs / "submission_002_pilot_paraphrase.pdf", PARAPHRASE_PAGES)
    create_pdf(pdfs / "submission_003_cooling_roofs.pdf", ROOF_PAGES)
    create_pdf(pdfs / "submission_004_llm_style.pdf", AI_STYLE_PAGES)
    (pdfs / "submission_005_degraded.pdf").write_bytes(b"")
    create_docx(docs / "submission_001_exact_copy.docx", SOURCE_PAGES)
    create_docx(docs / "submission_002_pilot_paraphrase.docx", DOCX_PARAPHRASE_PAGES)
    create_docx(docs / "submission_003_rain_gardens.docx", RAIN_PAGES)
    create_docx(docs / "submission_004_repair_cafe.docx", REPAIR_PAGES)
    create_docx(docs / "submission_005_seed_exchange.docx", SEED_PAGES)
    video_meta = {}
    video_specs = [
        ("pilot_readout.mp4", "Cooler roofs, measured carefully", "Surface cooling, indoor response and energy readings", 15, (54, 164, 159)),
        ("rain_garden_brief.mp4", "Rain garden field check", "Inlet, drawdown and planted basin observations", 25, (83, 160, 111)),
        ("tool_library_brief.mp4", "Tool library return desk", "Inspection, safe storage and borrower support", 30, (195, 130, 62)),
    ]
    for file_name, title, subtitle, duration, accent in video_specs:
        wav_path = args.audio_dir / (Path(file_name).stem + ".wav")
        if not wav_path.is_file():
            raise SystemExit(f"Missing synthesized audio {wav_path}; run . .\\generate_audio.ps1 first")
        video_meta[file_name] = create_mp4(DATA / "mp4" / file_name, wav_path, title, subtitle, duration, accent)
    default_audio_dir = (ROOT / ".audio_build").resolve()
    if args.audio_dir.resolve() == default_audio_dir and args.audio_dir.exists():
        shutil.rmtree(args.audio_dir)

    source_passage = SOURCE_PAGES[0][1][0]
    paraphrase_pairs = [{"source_page": i + 1, "paraphrase_page": i + 1, "description": f"Equivalent operational findings and study facts, independently phrased on page {i + 1}."} for i in range(8)]
    cross_passage = VIDEO_SCRIPTS["pilot_readout.mp4"]
    manifest = {
        "schema_version": "1.0",
        "dataset_version": "5.0",
        "dataset_name": "AuthenIQ Synthetic Multimodal Benchmark v5",
        "description": "Fictional, authored-for-benchmark case studies designed to test exact, paraphrase and cross-modal detection with independent controls.",
        "total_document_count": 13,
        "counts": {"pdf": 5, "docx": 5, "mp4": 3},
        "reproducibility": {"generator": "generate_dataset.py", "text_rendering": "PyMuPDF and python-docx with fixed source strings", "speech": "Offline Windows System.Speech using Microsoft Zira Desktop at rate 0", "video": "PyAV H.264/AAC, 10 fps, deterministic scene graphics", "video_metadata": video_meta, "note": "The spoken script is recorded in the manifest. H.264/AAC encoder versions may change byte-for-byte output while preserving content and timings."},
        "ground_truth": {
            "exact_copy": [{"files": ["pdf/submission_001_pilot_source.pdf", "docx/submission_001_exact_copy.docx"], "description": "DOCX 001 uses the same title, page headings and substantive paragraphs as PDF 001.", "passage": source_passage, "locations": {"submission_001_pilot_source.pdf": "page 1", "submission_001_exact_copy.docx": "page 1"}}],
            "paraphrase": [
                {"files": ["pdf/submission_001_pilot_source.pdf", "pdf/submission_002_pilot_paraphrase.pdf"], "description": "The second report restates all eight core operational findings from the Larkspur food-recovery study in substantially different wording.", "page_pairs": paraphrase_pairs},
                {"files": ["pdf/submission_002_pilot_paraphrase.pdf", "docx/submission_002_pilot_paraphrase.docx"], "description": "DOCX 002 is an independent restatement of the same eight-page-group findings in the paraphrase report.", "page_pairs": paraphrase_pairs},
            ],
            "cross_modal": [{"files": ["pdf/submission_003_cooling_roofs.pdf", "mp4/pilot_readout.mp4"], "description": "The video reads the substantive finding from PDF 003 page 4 verbatim.", "source_location": "PDF page 4, first paragraph", "spoken_timestamp": f"00:00:00.000–00:00:{video_meta['pilot_readout.mp4']['speech_duration_seconds']:05.3f}", "passage": cross_passage, "spoken_text": VIDEO_SCRIPTS["pilot_readout.mp4"]}],
            "ai_style_indicator": {"file": "pdf/submission_004_llm_style.pdf", "label": "deliberately uniform formal synthetic prose", "authorship_status": "Unverified; this is a style-indicator case, not evidence of AI authorship."},
            "independent_negative_controls": ["docx/submission_003_rain_gardens.docx", "docx/submission_004_repair_cafe.docx", "docx/submission_005_seed_exchange.docx", "mp4/rain_garden_brief.mp4", "mp4/tool_library_brief.mp4"],
            "degraded_input": {"file": "pdf/submission_005_degraded.pdf", "condition": "zero-byte file", "expected_handling": "graceful extraction failure without terminating a batch"},
        },
        "quality_controls": {
            "shared_assignment_boilerplate": "None. No repeated assignment prompt or benchmark disclaimer is inserted.",
            "headers_and_footers": "No repeated document-wide text headers or footers are used.",
            "negative_controls": "Independent original reports and video scripts have distinct settings, examples and vocabulary; only ordinary English overlap is expected.",
            "ai_indicator": "The formal lighting report is deliberately uniform in style. Its authorship is synthetic and unverified; the label is not an authorship claim.",
        },
        "files": [],
    }
    file_labels = {
        "submission_001_pilot_source.pdf": ("original_food_recovery_source", True, False, False, ["docx/submission_001_exact_copy.docx"], ["pdf/submission_002_pilot_paraphrase.pdf"], []),
        "submission_002_pilot_paraphrase.pdf": ("deliberate_food_recovery_paraphrase", False, False, False, [], ["pdf/submission_001_pilot_source.pdf", "docx/submission_002_pilot_paraphrase.docx"], []),
        "submission_003_cooling_roofs.pdf": ("independent_cooling_roof_report_with_spoken_passage", True, False, False, [], [], ["mp4/pilot_readout.mp4"]),
        "submission_004_llm_style.pdf": ("uniform_formal_style_indicator_only", True, True, False, [], [], []),
        "submission_005_degraded.pdf": ("intentional_zero_byte_input", False, False, True, [], [], []),
        "submission_001_exact_copy.docx": ("exact_copy_of_pilot_source", False, False, False, ["pdf/submission_001_pilot_source.pdf"], [], []),
        "submission_002_pilot_paraphrase.docx": ("deliberate_food_recovery_paraphrase", False, False, False, [], ["pdf/submission_002_pilot_paraphrase.pdf"], []),
        "submission_003_rain_gardens.docx": ("independent_original_rain_garden_report", True, False, False, [], [], []),
        "submission_004_repair_cafe.docx": ("independent_original_repair_cafe_report", True, False, False, [], [], []),
        "submission_005_seed_exchange.docx": ("independent_original_seed_exchange_report", True, False, False, [], [], []),
        "pilot_readout.mp4": ("spoken_cross_modal_source_passage", False, False, False, [], [], ["pdf/submission_003_cooling_roofs.pdf"]),
        "rain_garden_brief.mp4": ("independent_original_rain_garden_video", True, False, False, [], [], []),
        "tool_library_brief.mp4": ("independent_original_tool_library_video", True, False, False, [], [], []),
    }
    docx_section_counts = {
        "submission_001_exact_copy.docx": len(SOURCE_PAGES),
        "submission_002_pilot_paraphrase.docx": len(DOCX_PARAPHRASE_PAGES),
        "submission_003_rain_gardens.docx": len(RAIN_PAGES),
        "submission_004_repair_cafe.docx": len(REPAIR_PAGES),
        "submission_005_seed_exchange.docx": len(SEED_PAGES),
    }
    per_file_descriptions = {
        "submission_001_pilot_source.pdf": "Eight-page original analysis of the Larkspur food-recovery trial.",
        "submission_002_pilot_paraphrase.pdf": "Eleven-page substantively reworded account of the same trial and its measured outcomes.",
        "submission_003_cooling_roofs.pdf": "Thirteen-page independent thermal monitoring report; page 4 contains the only designated spoken finding.",
        "submission_004_llm_style.pdf": "Fifteen-page report about adaptive harbor lighting, written in deliberately uniform formal prose for a style-indicator test.",
        "submission_005_degraded.pdf": "Intentional empty PDF used to check graceful failure handling.",
        "submission_001_exact_copy.docx": "Word copy of the title, headings and substantive text in the food-recovery source PDF.",
        "submission_002_pilot_paraphrase.docx": "Eleven-section restatement of the findings in the food-recovery paraphrase PDF.",
        "submission_003_rain_gardens.docx": "Independent report on a Marrow Lane rain garden.",
        "submission_004_repair_cafe.docx": "Independent report about the Dockside Repair Table.",
        "submission_005_seed_exchange.docx": "Independent report about the Juniper Steps Seed Exchange.",
        "pilot_readout.mp4": "Offline English speech reads the cooling-roof passage from PDF page 4.",
        "rain_garden_brief.mp4": "Independent narrated rain-garden maintenance briefing.",
        "tool_library_brief.mp4": "Independent narrated tool-lending library briefing.",
    }
    inventory = []
    for folder in ("pdf", "docx", "mp4"):
        for path in sorted((DATA / folder).glob("*")):
            entry = {"file_name": path.name, "path": f"sample_submissions/{folder}/{path.name}", "format": folder.upper(), "bytes": path.stat().st_size}
            category, is_original, ai_style, degraded, exact, paraphrases, cross_modal = file_labels[path.name]
            entry.update({"ground_truth_category": category, "description": per_file_descriptions[path.name], "expected_exact_matches": exact, "expected_paraphrase_matches": paraphrases, "expected_cross_modal_matches": cross_modal, "ai_style_indicator_sample": ai_style, "authorship_verified": False if ai_style else None, "is_original": is_original, "is_degraded": degraded})
            if folder == "pdf" and path.stat().st_size:
                d = fitz.open(path)
                entry["page_count"] = len(d)
                d.close()
            elif folder == "docx":
                entry["page_count"] = docx_section_counts[path.name]
                entry["page_count_basis"] = "one authored section per explicit page break; expected Word pagination"
            elif folder == "mp4":
                entry.update(video_meta[path.name])
                entry["spoken_text"] = VIDEO_SCRIPTS[path.name]
            if path.name in ("submission_001_pilot_source.pdf", "submission_001_exact_copy.docx"):
                entry["relationship_passage"] = source_passage
            elif path.name in ("submission_002_pilot_paraphrase.pdf", "submission_002_pilot_paraphrase.docx"):
                entry["relationship_description"] = "See page-pair ground truth; corresponding findings are reworded rather than copied."
            elif path.name == "submission_003_cooling_roofs.pdf":
                entry["relationship_passage"] = cross_passage
                entry["relationship_location"] = "page 4, first paragraph"
            elif path.name == "pilot_readout.mp4":
                entry["relationship_passage"] = VIDEO_SCRIPTS[path.name]
                entry["relationship_timestamp"] = manifest["ground_truth"]["cross_modal"][0]["spoken_timestamp"]
            inventory.append(entry)
    manifest["files"] = inventory
    (ROOT / "sample_submissions_v5" / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
