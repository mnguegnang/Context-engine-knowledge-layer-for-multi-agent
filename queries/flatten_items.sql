-- Flatten SALT to 1 row per sales order item (blueprint STAGE 2.3).
--
-- Join logic: Klein et al. (2025), arXiv:2501.03413v1, Appendix A.4, Listing 1, lines 32-50, p. 9:
--   items INNER JOIN header on SalesDocument (lines 32-34);
--   LEFT JOIN I_Customer once per partner role on Customer (lines 35-42);
--   LEFT JOIN I_AddrOrgNamePostalAddress once per role on AddressID (lines 43-50).
-- Output columns:
--   1-28  the columns of SAP's released JoinedTables_{train,test}.parquet, same names and order
--         (Listing 1 selects no IncotermsClassification field; the released file carries both);
--   29-36 the Country/Region columns Listing 1 selects (lines 19-20, 22-23, 25-26, 28-29),
--         with Listing 1's names in the upper case used by the released files.
-- The 4 source tables are the DuckDB tables built from the released files (see config.yaml).
SELECT
    h.SALESDOCUMENT,
    h.SALESOFFICE,
    h.SALESGROUP,
    h.CUSTOMERPAYMENTTERMS,
    h.SHIPPINGCONDITION,
    h.SALESDOCUMENTTYPE,
    h.SALESORGANIZATION,
    h.DISTRIBUTIONCHANNEL,
    h.ORGANIZATIONDIVISION,
    h.BILLINGCOMPANYCODE,
    h.TRANSACTIONCURRENCY,
    h.CREATIONDATE,
    h.CREATIONTIME,
    h.INCOTERMSCLASSIFICATION AS HEADERINCOTERMSCLASSIFICATION,
    i.SALESDOCUMENTITEM,
    i.PLANT,
    i.SHIPPINGPOINT,
    i.SALESDOCUMENTITEMCATEGORY,
    i.PRODUCT,
    i.SOLDTOPARTY,
    i.SHIPTOPARTY,
    i.BILLTOPARTY,
    i.PAYERPARTY,
    i.INCOTERMSCLASSIFICATION AS ITEMINCOTERMSCLASSIFICATION,
    sold_c.ADDRESSID AS ADDRESSID_SOLDTOPARTY,
    bill_c.ADDRESSID AS ADDRESSID_BILLTOPARTY,
    payer_c.ADDRESSID AS ADDRESSID_PAYERPARTY,
    ship_c.ADDRESSID AS ADDRESSID_SHIPTOPARTY,
    sold_a.COUNTRY AS SOLDTOPARTYCOUNTRY,
    sold_a.REGION AS SOLDTOPARTYREGION,
    ship_a.COUNTRY AS SHIPTOCOUNTRY,
    ship_a.REGION AS SHIPTOPARTYREGION,
    bill_a.COUNTRY AS BILLTOPARTYCOUNTRY,
    bill_a.REGION AS BILLTOPARTYREGION,
    payer_a.COUNTRY AS PAYERCOUNTRY,
    payer_a.REGION AS PAYERREGION
FROM sales_document_item AS i
    INNER JOIN sales_document AS h ON h.SALESDOCUMENT = i.SALESDOCUMENT
    LEFT JOIN customer AS sold_c ON i.SOLDTOPARTY = sold_c.CUSTOMER
    LEFT JOIN customer AS ship_c ON i.SHIPTOPARTY = ship_c.CUSTOMER
    LEFT JOIN customer AS bill_c ON i.BILLTOPARTY = bill_c.CUSTOMER
    LEFT JOIN customer AS payer_c ON i.PAYERPARTY = payer_c.CUSTOMER
    LEFT JOIN address AS sold_a ON sold_a.ADDRESSID = sold_c.ADDRESSID
    LEFT JOIN address AS ship_a ON ship_a.ADDRESSID = ship_c.ADDRESSID
    LEFT JOIN address AS bill_a ON bill_a.ADDRESSID = bill_c.ADDRESSID
    LEFT JOIN address AS payer_a ON payer_a.ADDRESSID = payer_c.ADDRESSID
