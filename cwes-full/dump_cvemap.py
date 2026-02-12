import os
import json
import subprocess
from datetime import datetime, date
from concurrent.futures import ThreadPoolExecutor, as_completed

# Setul tău de CWE-uri
all_cwe = {'CWE-1272', 'CWE-269', 'CWE-261', 'CWE-1047', 'CWE-837', 'CWE-304', 'CWE-1112', 'CWE-914', 'CWE-288', 'CWE-684', 'CWE-927', 'CWE-362', 'CWE-494', 'CWE-11', 'CWE-1234', 'CWE-307', 'CWE-334', 'CWE-1204', 'CWE-1279', 'CWE-939', 'CWE-117', 'CWE-1287', 'CWE-35', 'CWE-563', 'CWE-502', 'CWE-1018', 'CWE-262', 'CWE-644', 'CWE-783', 'CWE-159', 'CWE-329', 'CWE-22', 'CWE-549', 'CWE-368', 'CWE-15', 'CWE-64', 'CWE-240', 'CWE-1023', 'CWE-704', 'CWE-405', 'CWE-1283', 'CWE-406', 'CWE-1259', 'CWE-177', 'CWE-674', 'CWE-1241', 'CWE-1263', 'CWE-191', 'CWE-342', 'CWE-1190', 'CWE-1325', 'CWE-253', 'CWE-448', 'CWE-85', 'CWE-1103', 'CWE-830', 'CWE-653', 'CWE-313', 'CWE-524', 'CWE-394', 'CWE-1274', 'NVD-CWE-Other', 'CWE-708', 'CWE-25', 'CWE-1270', 'CWE-148', 'CWE-690', 'CWE-1288', 'CWE-916', 'CWE-1026', 'CWE-258', 'CWE-1125', 'CWE-835', 'CWE-1298', 'CWE-385', 'CWE-599', 'CWE-763', 'CWE-74', 'CWE-555', 'CWE-834', 'CWE-284', 'CWE-61', 'CWE-20', 'CWE-1083', 'CWE-669', 'CWE-908', 'CWE-28', 'CWE-664', 'CWE-788', 'CWE-757', 'CWE-1285', 'CWE-451', 'CWE-331', 'CWE-271', 'CWE-770', 'CWE-280', 'CWE-1300', 'CWE-824', 'CWE-378', 'CWE-1393', 'CWE-337', 'CWE-431', 'CWE-294', 'CWE-1258', 'CWE-244', 'CWE-471', 'CWE-311', 'CWE-1236', 'CWE-639', 'CWE-75', 'CWE-264', 'CWE-455', 'CWE-168', 'CWE-1391', 'CWE-248', 'CWE-1329', 'CWE-1386', 'CWE-435', 'CWE-219', 'CWE-643', 'CWE-707', 'CWE-306', 'CWE-697', 'CWE-627', 'CWE-363', 'CWE-1247', 'CWE-424', 'CWE-119', 'CWE-78', 'CWE-601', 'CWE-185', 'CWE-616', 'CWE-480', 'CWE-1077', 'CWE-197', 'CWE-36', 'CWE-680', 'CWE-176', 'CWE-121', 'CWE-282', 'CWE-88', 'CWE-187', 'CWE-140', 'CWE-297', 'CWE-234', 'CWE-336', 'CWE-268', 'CWE-320', 'CWE-530', 'CWE-120', 'CWE-193', 'CWE-265', 'CWE-1050', 'CWE-1303', 'CWE-778', 'CWE-798', 'CWE-59', 'CWE-241', 'CWE-328', 'CWE-279', 'CWE-295', 'CWE-348', 'CWE-444', 'CWE-1334', 'CWE-250', 'CWE-756', 'CWE-701', 'CWE-789', 'CWE-426', 'CWE-1284', 'CWE-843', 'CWE-665', 'CWE-34', 'CWE-799', 'CWE-278', 'CWE-293', 'CWE-86', 'CWE-1336', 'CWE-290', 'CWE-270', 'CWE-154', 'CWE-615', 'CWE-703', 'CWE-611', 'CWE-357', 'CWE-77', 'CWE-263', 'CWE-620', 'CWE-792', 'CWE-807', 'CWE-237', 'CWE-823', 'CWE-173', 'CWE-205', 'CWE-364', 'CWE-825', 'CWE-645', 'CWE-303', 'CWE-525', 'CWE-19', 'CWE-228', 'CWE-913', 'CWE-73', 'CWE-457', 'CWE-410', 'CWE-322', 'CWE-212', 'CWE-231', 'CWE-200', 'CWE-762', 'CWE-374', 'CWE-447', 'CWE-466', 'CWE-310', 'CWE-1299', 'CWE-779', 'CWE-344', 'CWE-755', 'CWE-260', 'CWE-367', 'CWE-612', 'CWE-476', 'CWE-1188', 'CWE-440', 'CWE-758', 'CWE-540', 'CWE-138', 'CWE-95', 'CWE-14', 'CWE-749', 'CWE-842', 'CWE-587', 'CWE-392', 'CWE-1076', 'CWE-603', 'CWE-275', 'CWE-340', 'CWE-532', 'CWE-571', 'CWE-1321', 'CWE-26', 'CWE-657', 'CWE-413', 'CWE-118', 'CWE-345', 'CWE-80', 'CWE-346', 'CWE-1295', 'CWE-683', 'CWE-1108', 'CWE-83', 'CWE-1059', 'CWE-436', 'CWE-862', 'CWE-548', 'CWE-1173', 'CWE-76', 'CWE-437', 'CWE-316', 'CWE-384', 'CWE-123', 'CWE-87', 'CWE-403', 'CWE-1253', 'CWE-267', 'CWE-539', 'CWE-281', 'CWE-472', 'CWE-183', 'CWE-1281', 'CWE-332', 'CWE-89', 'CWE-319', 'CWE-124', 'CWE-598', 'CWE-116', 'CWE-257', 'CWE-923', 'CWE-488', 'CWE-201', 'CWE-1004', 'CWE-1021', 'CWE-1230', 'CWE-184', 'CWE-99', 'CWE-943', 'CWE-590', 'CWE-408', 'CWE-130', 'CWE-358', 'CWE-565', 'CWE-434', 'CWE-915', 'CWE-646', 'CWE-428', 'CWE-266', 'CWE-214', 'CWE-32', 'CWE-227', 'CWE-326', 'CWE-204', 'CWE-1039', 'CWE-122', 'CWE-567', 'CWE-551', 'CWE-1049', 'CWE-236', 'CWE-209', 'CWE-213', 'CWE-131', 'CWE-732', 'CWE-1275', 'CWE-125', 'CWE-650', 'CWE-523', 'CWE-285', 'CWE-255', 'CWE-419', 'CWE-636', 'CWE-693', 'CWE-91', 'CWE-235', 'CWE-230', 'CWE-308', 'CWE-1221', 'CWE-226', 'CWE-759', 'CWE-420', 'CWE-640', 'CWE-441', 'CWE-671', 'CWE-40', 'CWE-706', 'CWE-863', 'CWE-456', 'CWE-223', 'CWE-449', 'CWE-167', 'CWE-925', 'CWE-141', 'CWE-682', 'CWE-918', 'CWE-924', 'CWE-1057', 'CWE-544', 'CWE-941', 'CWE-291', 'CWE-82', 'CWE-354', 'CWE-352', 'CWE-335', 'CWE-805', 'CWE-312', 'CWE-338', 'CWE-178', 'CWE-1218', 'CWE-1038', 'CWE-79', 'CWE-1394', 'CWE-98', 'CWE-787', 'CWE-1289', 'CWE-150', 'CWE-656', 'CWE-37', 'CWE-327', 'CWE-617', 'CWE-917', 'CWE-1333', 'CWE-1246', 'CWE-318', 'CWE-299', 'CWE-158', 'CWE-29', 'CWE-782', 'CWE-298', 'CWE-686', 'CWE-425', 'CWE-273', 'CWE-450', 'CWE-912', 'CWE-259', 'CWE-909', 'CWE-155', 'CWE-786', 'CWE-1385', 'CWE-192', 'CWE-96', 'CWE-128', 'CWE-479', 'CWE-760', 'CWE-189', 'CWE-641', 'CWE-90', 'CWE-771', 'CWE-254', 'CWE-31', 'CWE-1326', 'CWE-475', 'CWE-324', 'CWE-1390', 'CWE-921', 'CWE-286', 'CWE-126', 'CWE-180', 'CWE-144', 'CWE-1224', 'CWE-710', 'CWE-149', 'CWE-407', 'CWE-470', 'CWE-648', 'CWE-399', 'CWE-249', 'CWE-534', 'CWE-366', 'CWE-21', 'CWE-401', 'CWE-822', 'CWE-215', 'CWE-27', 'CWE-196', 'CWE-388', 'CWE-790', 'CWE-521', 'CWE-1240', 'CWE-688', 'CWE-24', 'CWE-772', 'CWE-325', 'CWE-526', 'CWE-404', 'CWE-820', 'CWE-538', 'CWE-356', 'CWE-23', 'CWE-166', 'CWE-369', 'CWE-395', 'CWE-256', 'CWE-506', 'CWE-489', 'CWE-277', 'CWE-379', 'CWE-791', 'CWE-1342', 'CWE-296', 'CWE-527', 'CWE-1291', 'CWE-421', 'CWE-1037', 'CWE-134', 'CWE-780', 'CWE-321', 'CWE-1319', 'CWE-667', 'CWE-610', 'CWE-114', 'NVD-CWE-noinfo', 'CWE-670', 'CWE-412', 'CWE-829', 'CWE-497', 'CWE-1104', 'CWE-129', 'CWE-1320', 'CWE-1260', 'CWE-940', 'CWE-350', 'CWE-208', 'CWE-691', 'CWE-613', 'CWE-199', 'CWE-1282', 'CWE-16', 'CWE-377', 'CWE-1231', 'CWE-1244', 'CWE-315', 'CWE-50', 'CWE-676', 'CWE-453', 'CWE-353', 'CWE-317', 'CWE-839', 'CWE-92', 'CWE-416', 'CWE-115', 'CWE-446', 'CWE-274', 'CWE-804', 'CWE-112', 'CWE-841', 'CWE-400', 'CWE-922', 'CWE-602', 'CWE-1389', 'CWE-355', 'CWE-588', 'CWE-815', 'CWE-415', 'CWE-81', 'CWE-552', 'CWE-1392', 'CWE-203', 'CWE-681', 'CWE-202', 'CWE-349', 'CWE-606', 'CWE-305', 'CWE-662', 'CWE-836', 'CWE-390', 'CWE-330', 'CWE-561', 'CWE-41', 'CWE-427', 'CWE-289', 'CWE-754', 'CWE-232', 'CWE-283', 'CWE-287', 'CWE-1335', 'CWE-65', 'CWE-522', 'CWE-351', 'CWE-371', 'CWE-402', 'CWE-409', 'CWE-195', 'CWE-302', 'CWE-229', 'CWE-942', 'CWE-672', 'CWE-194', 'CWE-1022', 'CWE-460', 'CWE-94', 'CWE-276', 'CWE-170', 'CWE-341', 'CWE-838', 'CWE-172', 'CWE-776', 'CWE-459', 'CWE-252', 'CWE-591', 'CWE-359', 'CWE-146', 'CWE-794', 'CWE-84', 'CWE-597', 'CWE-1027', 'CWE-372', 'CWE-1352', 'CWE-1220', 'CWE-233', 'CWE-347', 'CWE-689', 'CWE-242', 'CWE-300', 'CWE-1250', 'CWE-179', 'CWE-210', 'CWE-926', 'CWE-784', 'CWE-1107', 'CWE-696', 'CWE-911', 'CWE-477', 'CWE-113', 'CWE-1327', 'CWE-272', 'CWE-323', 'CWE-474', 'CWE-93', 'CWE-647', 'CWE-840', 'CWE-826', 'CWE-562', 'CWE-614', 'CWE-1278', 'CWE-821', 'CWE-391', 'CWE-833', 'CWE-550', 'CWE-190', 'CWE-694', 'CWE-702', 'CWE-668', 'CWE-642', 'CWE-1118', 'CWE-501', 'CWE-1286'}

# Data de început
start_date = date(2022, 4, 1)
current_date = date.today()
days_passed = (current_date - start_date).days

def process_cwe(cwe_code: str):
    """
    Rulează pentru un singur CWE toate apelurile cvemap și salvează rezultatul
    într-un fișier JSON numit <cwe>.json.
    """
    item = cwe_code.lower()
    aggregated = []

    if os.path.isfile(f"{item}.json"):
        print(f"{item}.json exists")
        return cwe_code

    for day in range(1, days_passed + 1):
        cmd = ["cvemap", "-age", str(day), "-cwe", item, "-j"]
        try:
            output = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
            data = json.loads(output)
            # Dacă răspunsul este listă, extinde; altfel adaugă obiectul
            if isinstance(data, list):
                aggregated.extend(data)
            else:
                aggregated.append(data)
        except subprocess.CalledProcessError:
            # Apelul cvemap a eșuat (de ex. nu există date pentru ziua respectivă)
            continue
        except json.JSONDecodeError:
            # Output invalid JSON
            continue

    # Scrie fișierul JSON
    with open(f"{item}.json", "w", encoding="utf-8") as f:
        json.dump(aggregated, f, ensure_ascii=False, indent=2)

    print(f"[+] {cwe_code} → {len(aggregated)} obiecte scrise în {item}.json")
    return cwe_code

def main():
    # Poți ajusta numărul de thread-uri după resursele mașinii
    max_workers = 10

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_cwe, cwe): cwe for cwe in all_cwe}

        for future in as_completed(futures):
            cwe = futures[future]
            try:
                future.result()
            except Exception as e:
                print(f"[!] {cwe} a generat eroare: {e}")

if __name__ == "__main__":
    main()
